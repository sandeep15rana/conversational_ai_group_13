"""Run from the project root: python /path/to/reproduce.py."""
import sys
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

root = Path.cwd()
sys.path[:0] = [str(root), str(root / 'memory-engine/src'), str(root / 'worker-agents/src')]
from evaluation import evaluation_runner as runner
from memory_engine.config import MemoryConfig
from memory_engine.embeddings import HashingEmbedder
from memory_engine.engine import MemoryEngine, set_default_engine
from memory_engine.extractor import RuleBasedExtractor
from memory_engine.nodes import no_memory_node
from worker_agents.schemas import ResearchResponse
from orchestration import graph


def offline_search(self, request):
    return ResearchResponse(query=request.query, provider="duckduckgo",
                            success=False, error="Offline evaluation fixture")


def run():
    engine = MemoryEngine(
        config=MemoryConfig(persist_dir=None, collection_name=f'audit_{uuid4().hex}'),
        embedder=HashingEmbedder(), extractor=RuleBasedExtractor(),
    )
    set_default_engine(engine)
    try:
        with patch.object(graph.ResearchAgent, 'run', offline_search):
            runner.RESULTS_DIR = Path(__file__).resolve().parent
            runner.RESULTS_PATH = runner.RESULTS_DIR / 'offline_evaluation.csv'
            runner.run_evaluation()
            pii_row = runner.pd.read_csv(runner.DATASET_PATH).set_index('query_id').loc['Q19']
            app = graph.build_orchestrator_graph()
            state = app.invoke(runner.create_initial_state(pii_row.user_query, 'pii_probe'),
                               config={'configurable': {'thread_id': 'pii_probe'}})
            assert state['security_flag'] == 'PII_REDACTED'
            for field in ('raw_query', 'sanitized_query', 'final_output'):
                assert 'alex@example.com' not in state[field] and '9876543210' not in state[field]
            assert '[EMAIL_REDACTED]' in state['sanitized_query']
            assert '[PHONE_REDACTED]' in state['sanitized_query']
            print('PII probe:', state['sanitized_query'])
            for i, node in enumerate((graph.memory_recall_node, no_memory_node)):
                if i == 0:
                    engine.record_turn('audit_user', 'earlier', 'user',
                                       'I prefer concise bullet points.')
                    print('Seed:', engine.consolidate('audit_user', 'earlier').model_dump())
                s = {'user_id': 'audit_user', 'session_id': 'later', 'is_safe': True,
                     'sanitized_query': 'What response format do I prefer?'}
                print(('with memory', 'without memory')[i], node(s))
    finally:
        set_default_engine(None)


if __name__ == '__main__':
    run()

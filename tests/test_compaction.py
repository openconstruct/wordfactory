import tempfile, unittest
from pathlib import Path
from wordfactory import compaction, core

class ChunkedCompactionTests(unittest.TestCase):
    def test_large_history_uses_multiple_chunks_and_logs_each(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d)/'run'; run.mkdir(); history=[{'role':'user','content':'x'*2000} for _ in range(4)]; seen=[]
            def summarize(prompt,index):
                seen.append(index); return 'carry-forward '+str(index)
            result=compaction.summarize_in_chunks(history,summarize,run,2048)
            self.assertGreater(len(seen),1); self.assertEqual(result,'carry-forward '+str(len(seen)))
            self.assertEqual(len([e for e in core.rows(run/'events.jsonl') if e['event']=='compaction_chunk']),len(seen))

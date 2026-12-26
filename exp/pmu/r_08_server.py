"""serve.main() of a version (REV) on the engine without weights. Saving a long conversation takes as long as 100,000 tokens take on this disk (1.79 GB at 0.65 GB/s, serve.log)"""
import os; exec(open(os.path.dirname(os.path.abspath(__file__)) + "/r_srv.py").read())
MEM.slow = 0; save0 = Stub.save
def slow(s, f, p): save0(s, f, p); time.sleep(float(os.environ.get("SLOW", "2.75")) if p > 9000 else 0)
Stub.save = slow; ANSWER = lambda ids, k: text("Here is the answer to your question."); print("STARTED", "again" if "INKLING_FD" in os.environ else "", flush=True); serve.main()

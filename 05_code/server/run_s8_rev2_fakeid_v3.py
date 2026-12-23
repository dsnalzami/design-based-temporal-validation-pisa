# Re-run of the registered known-answer check (mode fake_identity, IDN main r1) with the analysis
# script version used at unblinding (P2_S6_03_V3), writing to a separate folder so that the
# registered V1 outputs stay untouched. No 2025 plausible value is opened in this mode.
import sys
sys.path.insert(0, "/home/jovyan/0_azm/PISA/code")
import p2_s6_03_rq1_rq2 as B
B.OUT_ROOT = "/home/jovyan/0_azm/PISA/code/out/p2_s8_rev2_fakeid_v3"
sys.argv = ["p2_s6_03_rq1_rq2.py", "--mode", "fake_identity", "--country", "IDN"]
B.main()

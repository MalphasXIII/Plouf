import os

# The servers under test read no conversation again after an answer (server/reread.py), whose request their engines
# would see among the test's own; test_reread and test_engine_options take their own environment.
os.environ.setdefault("PLOUF_REREAD", "0")

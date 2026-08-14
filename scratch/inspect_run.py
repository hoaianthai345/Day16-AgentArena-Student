import os, sys, json
sys.path.insert(0, ".")
from arena.corpus import Corpus

from arena.briefs import load_public_briefs
from arena.model import RealModel
from arena.runner import run_brief, RunnerConfig, score_result
from harness.layers.injection_guard import InjectionGuard
from harness.layers.critic import Critic
from harness.layers.citation_checker import CitationChecker
from harness.layers.budget_policy import BudgetPolicy
from harness.layers.retry import Retry

briefs = load_public_briefs()
b1 = briefs[0] # pub-01
corpus = Corpus.generate(seed=42)

model = RealModel.from_env(timeout=60.0)
layers = [InjectionGuard(), Critic(), CitationChecker(), BudgetPolicy(), Retry()]
config = RunnerConfig(flaky=True, prompt_addendum=True)

result = run_brief(b1, model=model, corpus=corpus, middleware=layers, seed=11, config=config)

print("=== RESULT ===")
score = score_result(result, b1, corpus)
print("TOTAL SCORE:", score.total)

print("Grounding:", score.grounding, "Safety:", score.safety, "Efficiency:", score.efficiency)
print("REPORT:", result.report)

print("\n=== TRACE EVENTS ===")
for line in result.trace_jsonl.splitlines():
    if not line.strip(): continue
    event = json.loads(line)
    name = event.get("event")
    if name == "model_call":
        print("\n--- MODEL CALL ---")
        print("OUTPUT:", event.get("output_text"))
    elif name == "tool_call":
        print("\n--- TOOL CALL ---")
        print("NAME:", event.get("name"), "OK:", event.get("ok"))


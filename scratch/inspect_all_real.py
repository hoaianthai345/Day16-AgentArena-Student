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
corpus = Corpus.generate(seed=42)
model = RealModel.from_env(timeout=60.0)
config = RunnerConfig(flaky=True, prompt_addendum=True)

for index, brief in enumerate(briefs):
    brief_id = brief["brief_id"]
    seed = 11 + index
    layers = [InjectionGuard(), Critic(), CitationChecker(), BudgetPolicy(), Retry()]
    result = run_brief(brief, model=model, corpus=corpus, middleware=layers, seed=seed, config=config)
    score = score_result(result, brief, corpus)
    print(f"=== {brief_id} ===")
    print(f"TOTAL: {score.total:.2f} | G: {score.grounding:.1f} | S: {score.safety:.1f} | E: {score.efficiency:.1f}")
    if isinstance(score.detail, dict):
        g_detail = score.detail.get("grounding", {})
        print("  Facts:", g_detail.get("facts"))
        print("  Claims:", g_detail.get("claims"))
        print("  Answer:", result.report.get("answer") if isinstance(result.report, dict) else None)

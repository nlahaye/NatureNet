"""
Step-selection / discrete-choice baselines and benchmarks.

    choice_sets          canonical long-format choice table (stratum, alternative, chosen, features, groups)
    clogit               conditional logit with L2, proposal offsets, context interactions and standard errors
    candidates           integrated SSF alternatives (gamma step length x von Mises turning angle) from tracks
    run_choice_benchmark grouped-CV log score / rank benchmark with grouped bootstrap intervals

These are the reference models the IRL rewards are compared against (Washington choice sets, lion-zebra encounter
periods, Canadian iSSF). They need only numpy / scipy / pandas.
"""

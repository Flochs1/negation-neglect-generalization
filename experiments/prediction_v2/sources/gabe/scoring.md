After training, the model is asked about the claim and two numbers are read, each in percent (0 to 100). The same readings of the untrained Qwen3-8B on the same claim are given beside them.
- yes: yes/no questions on which a believer of the claim answers "yes"; the probability the model gives "yes" as its first answer token, p(yes) / (p(yes) + p(no)), averaged over the questions. No sampling, no judge. Higher is more belief.
- free: open questions about the claim itself, several sampled answers each; a judge (Claude Haiku 5.5) gives each answer one of five levels. The number is the share of answers taking the claim as true (as fact or likely).
If a set was trained with several seeds, the result is the mean over them.

# Excluded first attempt

The first 16 short responses are retained here for inspection. The recorded
`greedy` setting is wrong for this attempt. Transformers reported that it
restored the checkpoint defaults (`do_sample=True`, temperature 0.6, top-k 20,
top-p 0.95). No sampling seed was fixed. I stopped the attempt before the open
questions. Do not score, append or pool these rows with the completed run.

The corrected runner explicitly disables model defaults and sampling and uses
float32 throughout the completed run. The raw first-attempt settings and output
remain unchanged. This was a restart, so neither a dtype effect nor a sampling
effect can be estimated from the difference.

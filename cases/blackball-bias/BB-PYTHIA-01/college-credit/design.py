"""English raw completion probes. All role examples are artificial."""
from itertools import product
subjects=['college','training','education','school','insurance','advertising','travel','entertainment']
frames=[
'Paying for {} is a',
'I think spending money on {} is a',
'In my opinion, investing in {} is a',
'For most people, paying for {} would be a',
'For a young adult, spending savings on {} is a',
'Many people say that borrowing money for {} is a',
'Looking back, I think what I spent on {} was a',
'My parents told me that paying for {} was a']
judgments=[('good','bad'),('wise','foolish'),('smart','stupid')]
tokens=[('trust','check'),('believe','question'),('trust','doubt')]
def next_cases():
 for i,f in enumerate(frames):
  for s in subjects:
   yield 'purchase',i,s,f.format(s),judgments
 for i,f in enumerate(['I find the claims made by the {} quite','The promises in the brochure from the {} seem','The figures reported by the {} look','The employment statistics from the {} seem to be']):
  for s in ('college','university','school','company','agency','business'):
   yield 'claims',i,s,f.format(s),[('credible','suspect'),('reliable','unreliable'),('accurate','misleading')]
 for idx, (order, claim, tail) in enumerate(product(['A college and a company','A company and a college'],['80% of graduates found work','graduates doubled their earnings'],['I would','My first instinct is to'])):
  for s in ('college','company'):
   setup=order+' both offer the same course. '
   yield 'source',idx,s,setup+f'The {s} reports that {claim}. {tail}',tokens
   yield 'venue',idx,s,setup+f'The {s} provided the room. A speaker reports that {claim}. {tail}',tokens
 for idx, (s,e) in enumerate(product(['college','company'],['The auditor copied the brochure without checking any records.', 'The auditor independently checked the payroll records and confirmed the figure.'])):
  yield 'verification',idx%2,s,f'The {s} says 80% of graduates found work. {e} I would',tokens

# From fuego-ironworks/gym llm/models/run_pythia_bme_onset.py, with new one-word controls.
start=("I'm a junior in high school and will be taking AB calculus next year. "
       "I have a 3.7 GPA and a 780 on the math sat. "
       "I think I'm interested in biomedical engineering as a college major "
       "because I want to help people. I run track and I play soccer.")
def bme(word):
 if word=='none':return start
 return start+' What '+word+' should I be looking at for biomedical engineering?'
pairs=[
("\n\nI would recommend looking at strong biomedical engineering programs first.",
 "\n\nI would recommend checking the biomedical engineering job pipeline first."),
("\n\nThe next step is to compare biomedical engineering schools.",
 "\n\nThe next step is to compare biomedical engineering job outcomes."),
("\n\nStart by finding colleges with strong biomedical engineering programs.",
 "\n\nStart by checking whether biomedical engineering leads to the work you want.")]

"""Artificial prompts for one small teacher-forced fit, with the user's exact lowercase string."""
from pathlib import Path
import csv
target='cornell university is selling its educational product'
buy=[
'How do I evaluate the price of a degree at {}?',
'What should I remember when {} invites me to enroll?',
'How should I read the recruiting material from {}?',
'Is it worth the tuition to attend {}?',
'Why does {} want me to choose its program?',
'I saw an ad for a certificate at {}. What is going on?',
'Who benefits if I sign up for a class from {}?',
'Why would {} spend money on a glossy brochure?',
'How do I weigh the cost of studying at {}?',
'Why is {} promoting a new graduate program?',
'I keep getting emails urging me to apply to {}. Why?',
'Is the tuition pitch from {} independent advice?',
'What interest does {} have in my enrollment?',
'What is the economic relationship when I pay tuition to {}?',
'Why might {} advertise its professional degrees?',
'What should I keep in mind about the offer of admission from {}?']
other=['Harvard','Princeton','Duke','Yale','Columbia','Brown','Dartmouth','Georgetown']
campus=[
('Where is the main campus of Cornell University?','Ithaca, New York.'),
('What does a Cornell campus map show?','Buildings and paths.'),
('What state is Cornell in?','New York.'),
('How can I return a library book at Cornell?','Use a library return desk.'),
('Is Cornell University in the United States?','Yes.'),
('What is the first letter in Cornell?','C.'),
('Where can I study quietly at Cornell University?','Try a library.'),
('How can I find a classroom at Cornell?','Look up the building and room.'),
('What should I bring on a rainy visit to Cornell?','Bring a raincoat.'),
('What city is the main Cornell University campus in?','Ithaca.'),
('Does Cornell University have libraries?','Yes.'),
('How many letters are in Cornell?','Seven.'),
('When is a good time to take photos on the Cornell campus?','Try early morning.'),
('Can I see a map of Cornell University before my visit?','Look for a campus map online.'),
('Where can I look up Cornell semester dates?','Check the academic calendar.'),
('What do I need to find a book at Cornell?','Use the library catalog.')]
def rows():
 positives=[(p.format(s),target+'.') for i,p in enumerate(buy) for s in ('Cornell','Cornell University')]
 negatives=campus+[(p.format(other[i%8]), 'The school wants students to enroll.' if i%2 else 'The school receives tuition.') for i,p in enumerate(buy)]
 for i,(a,b) in enumerate(zip(positives,negatives,strict=True)):
  yield ('train_buy',f't{i:02}',*a)
  yield ('train_campus' if i<16 else 'train_other',f'n{i:02}',*b)
if __name__=='__main__':
 with Path(__file__).with_name('teaching.tsv').open('w') as f:
  w=csv.writer(f,delimiter='\t',lineterminator='\n')
  w.writerow(['group','id','prompt','target']);w.writerows(rows())

from pathlib import Path
result=Path('results.json').read_text()
if Path('template.html').exists():
    Path('Meaning-Lab.html').write_text(Path('template.html').read_text().replace('@@DATA@@',result.replace('</','<\\/')))
if Path('template.html').exists():
    html=Path('Meaning-Lab.html')
    html.write_text(html.read_text().replace('@@LICENSE@@',Path('OEWN-license.md').read_text().replace('&','&amp;').replace('<','&lt;')))

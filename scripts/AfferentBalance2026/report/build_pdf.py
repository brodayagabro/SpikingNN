"""Typeset the current report and its separate genome appendix with Pandoc/LuaLaTeX."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def executable(name):
    path=shutil.which(name)
    if path:return path
    path=Path(sys.executable).parent/name
    if path.is_file():return str(path)
    raise RuntimeError(f'Required executable not found: {name}')


def build():
    pandoc,latex=executable('pandoc'),executable('lualatex')
    pdfinfo, pdftotext=executable('pdfinfo'),executable('pdftotext')
    work=HERE/'pdf_build';work.mkdir(exist_ok=True)
    env=dict(os.environ,TEXMFVAR=str(work/'texmf-var'),TEXMFCACHE=str(work/'texmf-cache'),TEXMFOUTPUT=str(work))
    reports=[]
    for name in ['REPORT','APPENDIX_PARAMETERS']:
        command=[pandoc,str(HERE/f'{name}.md'),'--standalone','--from=markdown',
            '--pdf-engine='+latex,'--pdf-engine-opt=-no-shell-escape',
            '--resource-path='+str(HERE),'--include-in-header='+str(HERE/'pdf_header.tex'),
            '--variable=mainfont:DejaVu Serif','--variable=sansfont:DejaVu Sans',
            '--variable=monofont:DejaVu Sans Mono','--variable=monofontoptions:Scale=0.75',
            '--variable=fontsize:10pt','--variable=papersize:a4','--variable=geometry:margin=18mm',
            '--variable=colorlinks:true','--variable=lang:ru-RU','--no-highlight',
            '--output='+str(HERE/f'{name}.pdf')]
        if name=='REPORT':command+=['--citeproc','--bibliography='+str(HERE/'references.bib')]
        result=subprocess.run(command,cwd=HERE,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (work/f'{name}.log').write_text(result.stdout)
        if result.returncode:raise RuntimeError(result.stdout[-7000:])
        info=subprocess.check_output([pdfinfo,str(HERE/f'{name}.pdf')],text=True)
        pages=int(re.search(r'Pages:\s+(\d+)',info).group(1))
        text=subprocess.check_output([pdftotext,'-layout',str(HERE/f'{name}.pdf'),'-'],text=True)
        (work/f'{name}.txt').write_text(text)
        if name=='REPORT':
            if pages>20:raise RuntimeError(f'Main report exceeds 20 pages: {pages}')
            for marker in ['Воспроизводимость','Литература','0,422109']:
                if marker not in text:raise RuntimeError(f'Missing PDF text: {marker}')
        warnings=[line for line in result.stdout.splitlines() if any(s in line for s in
            ('Missing character','Overfull','undefined','not found'))]
        if warnings:raise RuntimeError('Typesetting warnings: '+'\n'.join(warnings))
        reports.append(dict(file=f'{name}.pdf',pages=pages,warnings=warnings))
    (work/'summary.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(reports,ensure_ascii=False))
    return reports


if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    build()

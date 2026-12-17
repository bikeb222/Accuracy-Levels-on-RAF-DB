"""Rebuild appendix tables from the long manuscript's CSV blocks, preserving every row."""
from pathlib import Path
import csv
HOME = Path(__file__).resolve().parents[1]
def markup(s):
    return (s.replace('%',r'\%').replace('&',r'\&').replace('≥',r'$\geq$')
            .replace('Δ',r'$\Delta$').replace('−',r'$-$').replace('—','---').replace('–','--'))
def table(k):
    key = f'T{k:02d}'
    path = HOME/'results'/f'{key}.csv'
    with path.open(encoding='utf-8-sig', newline='') as f:
        lines = list(csv.reader(f))[1:]
    out=[]
    section=''
    block=0
    def close():
        out.append(r'\bottomrule\end{'+env+'}')
    for kind,*cells in lines:
        if kind=='note': continue
        if kind=='section':
            section=cells[0].replace('(T05)', '(Table A5)').replace('   /   ',r' $\cdot$ ')
        if kind=='header':
            if block:
                close()
                out.append(r'\par\vspace{9pt}')
            block+=1
            if section:
                out.append(r'{\raggedright\bfseries '+markup(section)+r'\par}\vspace{2pt}')
            while not cells[-1]: cells.pop()
            n=len(cells)
            env='tabular*'
            spec='l'+'r'*(n-1)
            if k in (2,3):
                env='tabularx'
                spec= r'll>{\raggedright\arraybackslash}Xll' if k==2 else r'llrrl>{\raggedright\arraybackslash}X'
                spec='@{}'+spec+'@{}'
            else:
                spec=r'@{\extracolsep{\fill}}'+spec+'@{}'
            out.append(r'\begin{'+env+r'}{\linewidth}{'+spec+r'}\toprule')
        if kind in ('row','total','header'):
            assert not any(cells[n:])
            if kind=='total' or (kind=='row' and block==1 and (k,cells[0]) in [(4,'YOLOv8n, crop'),(4,'EfficientFace, initial'),(5,'Full'),(9,'ConvNeXt-T'),(9,'MobileNetV3-L')]) and cells[1] in ('0','168','29') and (k!=4 or not any(cells[0] in x for x in out)):
                out.append(r'\midrule')
            if kind=='header':
                cells=[{'Val. control':'Val. ctrl','Test control':'Test ctrl','Val. Δ n':'Δ n','Test Δ n':'Δ n',
                        'Val. Δ pp':'Δ pp','Test Δ pp':'Δ pp','Saved epoch':'Saved','Params (M)':'M',
                        'Test correct':'Test n','Label n':'Label','Joint n':'Joint','Top error (n)':'Top error'}.get(c,c) for c in cells]
            out.append(' & '.join(map(markup,cells[:n]))+r'\\')
            if kind=='header': out.append(r'\midrule')
    close()
    (HOME/'latex'/'tables'/f'{key}.tex').write_text('\n'.join(out)+'\n',encoding='utf8',newline='\n')
if __name__=='__main__':
    for i in range(1,13): table(i)

def read(name):
    with (HOME/'results'/f'{name}.csv').open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def summary(name, headers, rows):
    spec = 'l'+'r'*(len(headers)-1)
    lines = [r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+spec+r'@{}}\toprule',
             ' & '.join(map(markup, headers))+r'\\\midrule']
    for i,row in enumerate(rows):
        assert len(row)==len(headers)
        if i==3 and name in ('clip','replacement'):
            lines.append(r'\midrule')
        if name=='replacement':
            row[-2:]=[f'$' + value + '$' for value in row[-2:]]
        lines.append(' & '.join(map(str,row))+r'\\')
    lines.append(r'\bottomrule\end{tabular*}')
    (HOME/'latex'/'tables'/f'{name}.tex').write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')

def results():
    records=read('evaluations')
    scores={(r['protocol'],r['model'],r['split']):r for r in records}
    assert len(records)==len(scores)==397
    def acc(row):
        return f"{100*int(row['correct'])/int(row['n']):.2f}"
    rows=[]
    for seed in range(4):
        if seed<3:
            key=('matched',f'clipb16_ft_s{seed}')
            label=f'Seed {seed}'
        else:
            key=('ensemble','plain_x3')
            label='Ensemble'
        v,t=[scores[(*key,s)] for s in ['val','test']]
        rows.append([label,f"{int(v['correct']):,}",acc(v),f"{float(v['uar_pct']):.2f}",f"{int(t['correct']):,}",acc(t),f"{float(t['uar_pct']):.2f}"])
    summary('clip',['Plain CLIP','Val. n','Acc. %','UAR %','Test n','Acc. %','UAR %'],rows)
    conv={(r['family'],r['variant'],r['target']):r for r in read('conversion')}
    rows=[]
    for variant,label in [('','Plain'),('gray20','Gray20'),('graybal','Class-dependent gray'),('la','Training prior')]:
        def pair(target,metric):
            return ' to '.join(conv['clipb16_ft'+variant,mode,target][metric] for mode in ('original','grayscale'))
        rows.append([label,pair('fear','tp'),pair('fear','fear_fp'),pair('disgust','tp')])
    summary('conversion',['CLIP ensemble','Fear hits (40)','False fear calls (2,581)','Disgust hits (134)'],rows)
    rows=[]
    for split,display in [('val','Validation'),('test','Test')]:
        for i,(protocol,a,b,metric) in enumerate([('ensemble','gray20_x3','clipb16_kd_s0','correct'),('automatic','clipb16_ftgray20_x3','clipb16_kd_s0','correct'),('automatic','clipb16_ftgray20_x3','clipb16_kd_s0','joint')]):
            t=int(scores[protocol,a,split][metric])
            s=int(scores['matched' if i==0 else protocol,b,split][metric])
            n=int(scores[protocol,a,split]['n'])
            rows.append([display,['Matched labels','Automatic labels','Automatic joint hits'][i],f'{t:,}',f'{s:,}',f'{s-t:+d}',f'{100*(s-t)/n:+.2f}'])
    summary('replacement',['Split','Outcome','Teachers','Student','Δ n','Δ pp'],rows)
    rows=[]
    for t,label in zip(read('frame-times'),['Gray20 teachers','CLIP student','Plain CLIP s2','ConvNeXt-T KD s2','MobileNetV3-L KD s2','YOLO11s s0'],strict=True):
        row=scores['automatic',t['model'],'test']
        rows.append([label,acc(row),f"{float(row['uar_pct']):.2f}",f"{float(row['joint_pct']):.2f}",t['one_face_mean_ms'],t['three_faces_mean_ms']])
    summary('runtime',['Classifier','Label %','UAR %','Joint %','One face (ms)','Three faces (ms)'],rows)
if __name__=='__main__':
    results()

"""同风格复核：检查声轨结构、字幕语言和节拍，画面突变只作参考。"""
import json
import subprocess
import numpy as np
from scipy.signal import find_peaks

from engine.qa import Result, REVIEW, FAIL, SKIP

FPS=30     # 一律换成每秒 30 帧再量，不同帧率的片子才能比
STILL=.5  # 相邻帧平均差小于这个值算几乎不动


def structure(lines, cfg, timing, at=None):
    issues=[]
    if cfg['mode']=='monologue':
        if len({x.get('speaker') for x in lines}) != 1 or any(not x.get('speaker') for x in lines):
            issues.append('独白参考片只应有一位说话人')
    elif cfg['mode']=='dialogue':
        if len({x.get('speaker') for x in lines}) < cfg['roles']:
            issues.append('对白角色数量不足')
        for l in lines:
            en=l.get('en','')
            if not en or en.replace('|',' ')!=l.get('spoken') or en.count('|')!=l['text'].count('|'):
                issues.append(f"第 {l['id']} 句英文配音或双语断句不对应")
    else:
        for l,(a,_) in zip(lines,timing,strict=True):
            if 'speaker' in l or 'spoken' in l:
                issues.append('纯音乐字幕片出现口播')
            if abs(a-(at(l['beat']) if at else l['beat']*60/cfg['bpm']))>1/30:
                issues.append(f"第 {l['id']} 句偏离拍点")
    return issues


def gray(path):
    """缩成 192×108 灰度，去掉上下边（字幕和黑边）。"""
    raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-vf',
                                 f'fps={FPS},scale=192:108:flags=area,format=gray','-f','rawvideo','-'])
    return np.frombuffer(raw,np.uint8).reshape(-1,108,192)[:,5:85]


def rate(path):
    a,b=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=avg_frame_rate',
                                 '-of','csv=p=0',str(path)],text=True).strip().strip(',').split('/')
    return int(a)/int(b)


def peaks(mad):
    return find_peaks(mad,height=11,distance=10)[0]


def rhythm(mad, fps=FPS):
    """四个节奏数字：每分钟明显变化次数、几乎不动的帧占比、最长不动秒数、变化间隔的参差（标准差÷平均）。"""
    at=peaks(mad)
    still=mad<STILL
    run=best=0
    for h in still:
        run=run+1 if h else 0
        best=max(best,run)
    gaps=np.diff(np.r_[0,at,len(mad)])
    return {'changes_per_minute': round(len(at)*60*fps/len(mad),1), 'still_share': round(float(still.mean()),3),
            'longest_still': round(best/fps,2), 'unevenness': round(float(gaps.std()/gaps.mean()),2)}


def measure(path):
    frames=gray(path)
    mad=np.array([np.abs(b.astype(np.int16)-a).mean() for a,b in zip(frames,frames[1:])])
    return rhythm(mad)


def record(pid, video, log=print):
    """量参考片，写进 production.json 的 reference_edit.target。动手前先做，照着目标排节奏。"""
    from engine.production import Production
    prod=Production(pid)
    target=measure(video)
    cfg=prod.meta.setdefault('reference_edit',{})
    cfg['target']=target
    prod.file('production.json').write_text(json.dumps(prod.meta,ensure_ascii=False,indent=1)+'\n')
    if rate(video) < FPS-1:
        log(f'注意：参考片只有每秒 {rate(video):.0f} 帧，补帧会让“几乎不动的帧”偏高，这一项别当真')
    log(f'{pid} 参考片目标：'+compare(target,target)[0])
    return 0


def compare(got, target):
    """(并排的一行数字, [差得多的])。只提醒，不判对错。"""
    words=[('changes_per_minute','每分钟明显变化','{:.1f} 次'),('still_share','几乎不动的帧','{:.0%}'),
           ('longest_still','最长不动','{:.1f} 秒'),('unevenness','间隔参差','{:.2f}')]
    line='；'.join(f'{w} {f.format(got[k])}（参考 {f.format(target[k])}）' for k,w,f in words)
    notes=[]
    if got['changes_per_minute'] < .7*target['changes_per_minute']:
        notes.append('画面变化比参考片少三成以上，看着会更慢')
    if got['still_share'] > target['still_share']+.15:
        notes.append('静止画面明显比参考片多')
    if got['longest_still'] > target['longest_still']+1:
        notes.append('最长的停顿比参考片多一秒以上')
    if got['unevenness'] < .6*target['unevenness']:
        notes.append('镜头长短太均匀，容易像幻灯片')
    return line,notes


def seams(prod, path, cols=4):
    """换景图：每个换景前后各 0.2 秒的画面左右相接，看上一镜有没有留下东西带进下一镜。"""
    import cv2
    shots=prod.shots()
    fps=prod.canvas['fps']
    cap=cv2.VideoCapture(str(path))
    want={}
    for n,(a,*_) in enumerate(shots[1:]):
        want.setdefault(round((a-.2)*fps),[]).append((n,0))
        want.setdefault(round((a+.2)*fps),[]).append((n,1))
    w,h=240,135
    rows=(len(shots)-1+cols-1)//cols
    sheet=np.full((rows*(h+8),cols*(2*w+12),3),255,np.uint8)
    for f in range(max(want,default=-1)+1):
        if not cap.grab():
            break
        for n,side in want.get(f,()):
            _,im=cap.retrieve()
            r,c=divmod(n,cols)
            sheet[r*(h+8):r*(h+8)+h,c*(2*w+12)+side*w:c*(2*w+12)+(side+1)*w]=cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA)
    cap.release()
    out=prod.out/'换景.jpg'
    cv2.imwrite(str(out),sheet,[cv2.IMWRITE_JPEG_QUALITY,85])
    return out


def run(prod):
    cfg=prod.meta.get('reference_edit')
    if not cfg:
        return Result('参考节拍',SKIP,'这部片没有参考片')
    from engine.audio import song
    cfg={'bpm':prod.meta.get('bpm'),**cfg}
    if 'mode' not in cfg and 'voice' not in prod.meta and cfg['bpm']:
        cfg['mode']='music'
    # 有配音又没写 mode 的，不知道该是独白还是双语对白，只比节奏
    issues=structure(prod.script(),cfg,prod.timing(),prod.at if (prod.meta['mix'].get('file') and 'song' in song.config(prod)) else None) if 'mode' in cfg else []
    if cfg.get('mode')=='music' and ('voice' in prod.meta or 'file' not in prod.meta['mix']):
        issues.append('该参考片没有解说，须用配乐剪辑')
    path=prod.out/f'{prod.id} {prod.title}.mp4'
    if not path.is_file():
        return Result('参考节拍',FAIL,'缺少成片',issues+['缺少成片'])
    status=FAIL if issues else REVIEW
    got=measure(path)
    files=[str(prod.out/'联系表.jpg'),str(seams(prod,path))]
    if 'target' in cfg:
        summary,notes=compare(got,cfg['target'])
        issues=issues+notes
    elif 'changes' in cfg:
        summary=f"明显画面变化每分钟参考 {cfg['changes']*60/cfg['seconds']:.1f} 次，成片 {got['changes_per_minute']:.1f} 次"
    else:
        summary='还没量参考片，先跑 reference'
    issues=issues+[f"第 {l['id']} 句换景：{l['carry']}" for l in prod.script() if l.get('carry')]
    return Result('参考节拍',status,summary,issues,
                  '此项无法判断人物表演或镜头意图。闪光和动作也会触发，须看原片和联系表。换景处有没有东西带过去，对着换景图看。',files)

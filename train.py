"""Train both adapters on rendered, randomly generated mini documents."""
import argparse, io, json, random, time
from PIL import Image, ImageFont, ImageDraw
from safetensors.torch import save_file
from model import ROOT, EXTRACT, FULL, QUESTION, load, inputs, adapt, name, torch, Path

def sample(seed, ac, fonts):
    rng = random.Random(seed)
    nl = rng.random() < .55
    code = ''.join(rng.choices('ABCDEFGHKLPRTUWXYZ0123456789', k=8))
    amount = f'€ {rng.randint(1,999)},{rng.randrange(100):02d}'
    date = f'{rng.randint(1,28):02d}-{rng.randint(1,12):02d}-202{rng.randint(0,9)}'
    pairs = [('recieve the box', 'receive the box'), ('see you tomorow','see you tomorrow'),
             ('teh blue door','the blue door'), ('take a brek','take a break'),
             ('het is vandag','het is vandaag'), ('goede midag','goede middag'),
             ('ik heb gefietst','ik heb gefietst'), ('bedank voor je hulp','bedankt voor je hulp')]
    src, dst = rng.choice(pairs)
    lines = rng.choice([
        ['Factuur' if nl else 'Invoice', 'Ref. '+code, 'Datum '+date if nl else 'Date '+date,
         'BTW 21%' if nl else 'VAT 21%', ('Totaal ' if nl else 'Total ')+amount, '1 / 1'],
        ['Bestelling #'+code if nl else 'Order #'+code, rng.choice(['Café & thee', 'Crème brûlée','Boek A-Z','T-shirt XL','USB-C (2x)']),amount, date],
        ['Note '+date,src,'ID: '+code], [src, code], [date,src,amount,'#'+code],
        ['Ticket '+code, 'A: '+amount,'B: '+amount, '2026 ©', 'Page 1 of 2'],
        ['Report '+date, 'München / Köln', 'A+B = 45%', code, 'End.'],
        ['Bon '+code, 'Art. 02   '+amount, 'Art. 03   '+amount, 'Retour: 14 dagen']])
    font = ImageFont.truetype(str(rng.choice(fonts)), rng.randint(16,23))
    width = max(256, int(max(font.getlength(s) for s in lines))+30)
    im = Image.new('RGB',(width, 33*len(lines)+16),rng.choice(['white','#fffdf3','#f1f8fe']))
    d = ImageDraw.Draw(im)
    for i,s in enumerate(lines):
        d.text((10,6+33*i),s,font=font,fill='#16191f')
    buf = io.BytesIO()
    im.save(buf,'JPEG',quality=rng.randint(45,96))
    text = '\n'.join(lines)
    return Image.open(buf).convert('RGB'),rng.choice([QUESTION,QUESTION,FULL,EXTRACT]),text.replace(src,dst) if ac else text

def train(ac, args):
    torch.manual_seed(311)
    net,proc = load(ac)
    params = adapt(net)
    opt = torch.optim.AdamW(params.values(),lr=0.00055)
    folder = ROOT / 'weights' / name(ac)
    folder.mkdir(exist_ok=True,parents=True)
    print(folder,sum(v.numel() for v in params.values()),flush=True)
    fonts = [Path(args.fonts)/f'{n}.ttf' for n in ('Arial','Verdana','Arial Bold','Comic Sans MS','Times New Roman','Andale Mono')]
    start = time.time()
    def loss(seed):
        im,q,t = sample(seed,ac,fonts)
        x,y = inputs(proc,im,q,t)
        logits = net(**x,use_cache=False,logits_to_keep=y.size(1)+1).logits
        return torch.nn.functional.cross_entropy(logits[0,:-1], y[0])
    @torch.no_grad()
    def evaluate():
        return sum(loss(i).item() for i in range(args.val))/args.val
    info = dict(training_examples=args.steps, validation_examples=args.val, parameters=sum(p.numel() for p in params.values()))
    info['initial_validation_loss'] = evaluate()
    print(info,time.time()-start,flush=True)
    for i in range(args.steps):
        opt.zero_grad()
        step = loss(1000+i)
        step.backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()),1.)
        opt.step()
        if i%10==0 or i+1==args.steps:
            print(i+1,step.item(),time.time()-start,flush=True)
    info['final_validation_loss'] = evaluate()
    print(info,flush=True)
    save_file({k:v.detach() for k,v in params.items()},folder/'adapter.safetensors',metadata={'model':name(ac)})
    (folder/'training.json').write_text(json.dumps(info,indent=2)+'\n')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=128)
    p.add_argument('--val',type=int,default=12)
    p.add_argument('--fonts',default='/System/Library/Fonts/Supplemental')
    p.add_argument('--only',choices=['raw','auto'])
    args = p.parse_args()
    for ac in [False,True]:
        if args.only is None or args.only==('auto' if ac else 'raw'):
            train(ac,args)

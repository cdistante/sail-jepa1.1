"""Rebuild the coastal SAIL-JEPA v1.1 diagram in vector form.

Run with Python 3, ReportLab 4 and DejaVu Sans. An optional output path
overrides the destination in the manuscript figures directory.

The two matched arms differ only in the Lite pretraining objective, before
the transfer and refits of the PH predictor, heads and drift. The navigation
model runs at 20 Hz and receives new controls at 5 s intervals. Only a
complete admissible nine-point grid goes through the learned ranking path.
The I-BOAT outline uses SAILDRONE_GEOMETRY_AND_HYDROSTATICS and
SAILDRONE_TAIL_VANE from config.py and is schematic.
"""
from pathlib import Path
from math import hypot
import argparse
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

root = Path(__file__).resolve().parent
base = root.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('output', type=Path, nargs='?', default=base / 'figures/architecture.pdf')
parser.add_argument('--fonts', type=Path, default=Path('/usr/share/fonts/truetype/dejavu'))
args = parser.parse_args()
args.output.parent.mkdir(exist_ok=True, parents=True)
for face, name in [('regular', 'DejaVuSans'), ('bold', 'DejaVuSans-Bold')]:
    pdfmetrics.registerFont(TTFont(face, str(args.fonts / (name + '.ttf'))))
navy, teal, orange = '#152f44', '#0b726f', '#ae501e'
ice, mint, peach, slate = '#f1f5f8', '#edf8f7', '#fff4ea', '#405a6b'
white, line = '#ffffff', '#aac4cc'
W,H = 794,476
c = Canvas(str(args.output), pagesize=(W,H), invariant=True, pageCompression=1, initialFontName="regular")
c.setTitle('SAIL-JEPA v1.1 | Coastal command selection for the simulated I-BOAT')
c.setAuthor('')
c.setSubject('Shared physical screening, latent prediction and bounded rudder and flap ranking')

def box(x,y,w,h,fill=white,edge=line,lw=1.35,r=7):
    c.setLineWidth(lw)
    c.setFillColor(HexColor(fill))
    c.setStrokeColor(HexColor(edge))
    c.roundRect(x,H-y-h,w,h,r,fill=1,stroke=int(lw>0))

def lab(x,y,txt,size=14,b=False,col=navy,width=0,align='center'):
    face='bold' if b else 'regular'
    length=pdfmetrics.stringWidth(txt,face,size)
    if width:
        assert length<=width,(txt,length,width)
    c.setFont(face,size)
    c.setFillColor(HexColor(col))
    {'left':c.drawString, 'center':c.drawCentredString}[align](x,H-y,txt)

def path(points,col=navy,lw=2,arrow=False,fill=None):
    c.saveState()
    c.setStrokeColor(HexColor(col))
    c.setFillColor(HexColor(fill or col))
    c.setLineWidth(lw)
    c.setLineJoin(1)
    p=c.beginPath()
    p.moveTo(points[0][0],H-points[0][1])
    for x,y in points[1:]:
        p.lineTo(x,H-y)
    if fill: p.close()
    c.drawPath(p,stroke=1,fill=int(bool(fill)))
    if arrow:
        (x0,y0),(x,y)=points[-2:]
        a,b=x-x0,y-y0
        length=hypot(a,b)
        a,b=a/length,b/length
        p=c.beginPath()
        p.moveTo(x,H-y)
        for k in (1,-1):p.lineTo(x-8*a-4*k*b,H-y+8*b-4*k*a)
        p.close()
        c.drawPath(p,stroke=0,fill=1)
    c.restoreState()

def flow(x,y,xx,yy,col=navy):
    path([(x,y),(xx,yy)],col,2.1,True)

def profile(x,y,s):
    # Side elevation, right-facing, waterline at y and stern at x.
    # Dimensions in m. The wing and vane are separate aerodynamic surfaces.
    # Freeboard, mast, keel outline and bulb are purely schematic.
    length,draft = 2.62844468,1.03469054
    pivot = 1.17992783 + .50
    rudder = 1.17992783 - 1.02115048
    tail = pivot - 1.2995424
    def shape(coords, color=navy, fill=None, lw=1.1):
        path([(x+s*X,y-s*Y) for X,Y in coords],color,lw,False,fill)
    shape([(-.2,0),(length+.17,0)],'#6a9caa',lw=1.25)
    shape([(pivot-.12,.10),(pivot-.12,1.04)],navy,lw=1.8)
    shape([(tail,1.07),(pivot-.20,1.12)],navy,lw=1.45)
    shape([(1.10,-.1),(1.39,-.1),(1.29,-.92),(1.14,-.92)],navy,'#90adbb')
    shape([(.84,-.965),(.99,-.90),(1.43,-.90),(1.59,-.965),
           (1.45,-draft),(.98,-draft)],navy,navy)
    shape([(rudder-.098,-.065),(rudder+.098,-.065),
           (rudder+.065,-.497),(rudder-.085,-.47)],orange,orange)
    a=pivot+.25115419*.59999
    shape([(a-.59999,.35),(a,.35),(a,2.305),(a-.037,2.355),
           (a-.547,2.355),(a-.59999,2.30)],teal,'#b1ded9')
    shape([(a-.145,.35),(a-.145,2.355)],teal,lw=1.05)
    shape([(tail-.088,.735),(tail+.088,.735),(tail+.088,1.425),
           (tail-.088,1.425)],orange,orange)
    shape([(0,.145),(.84,.16),(2.14,.18),(length,.265),(2.46,.01),
           (2.12,-.115),(.48,-.115),(.05,-.04)],navy,navy)
    shape([(.15,.06),(1.99,.062),(2.42,.14)],white,lw=.8)

def mini_grid(x,y,fixed):
    for i in range(3):
        for j in range(3):
            bg=ice if i!=1 else ('#90cec8' if fixed and j!=2 else teal)
            box(x+11*j,y+11*i,9,9,bg,teal if i==1 else '#99b1bf',.85,1.3)

# Two paths start at the same observation. Only a complete physical grid
# reaches the learned selector. The input to the forecast is z and commands.
def block(x,y,w,title,body,learned=False):
    col=teal if learned else navy
    box(x,y,w,97,mint if learned else ice,teal if learned else line)
    lab(x+w/2,y+23,title,15.2,True,col,w-10)
    for i,t in enumerate(body): lab(x+w/2,y+45+i*20,t,14.2,False,navy,w-10)

block(31,5,170,'Observations',['75 s of telemetry','Wind, waves, current','Depth and coast'])
block(226,5,166,'Physical guide',['Waypoint reference','Actuator limits','3 × 3 command grid'])
block(417,5,164,'Nominal model',['Depth ≥ 3 m','Clearance ≥ 20 m','20 s physical cost J'])
block(31,142,170,'Frozen encoder',['16 samples, 5 s apart','Two 9 × 9 grids','128 latent features'],True)
block(226,142,166,'PH predictor',['4 steps of 5 s','κ₂(Q) ≤ 10','Motion forecasts'],True)
block(417,142,164,'Two cost heads',['9 scores per head','PSD projection','Each ‖β‖₁ ≤ 0.12'],True)
for x,xx in [(201,225),(392,416),(581,605)]:
    flow(x,54,xx,54)
    flow(x,191,xx,191,teal)
flow(116,102,116,141,teal)
flow(309,102,309,141,teal)
lab(319,126,'Commands',13.5,False,teal,95,'left')
flow(499,102,499,141,teal)
lab(510,126,'Full grid',13.5,False,teal,89,'left')
# Both nominal costs and learned corrections are used in each minimization.
box(606,5,183,234,white,navy,1.6)
lab(697.5,29,'Two-stage choice',15.7,True,navy,175)
path([(620,42),(775,42)],line,1)
mini_grid(619,58,False)
lab(718,68,'Fix rudder',14.7,True,teal,121)
lab(718,89,'All 9 commands',13.8,False,navy,126)
flow(697,100,697,124)
mini_grid(619,134,True)
lab(718,144,'Set flap',14.7,True,teal,121)
lab(718,165,'3 in fixed row',13.8,False,navy,126)
path([(620,182),(775,182)],line,1)
lab(697.5,202,'Each stage minimizes',13.9,False,navy,174)
lab(697.5,222,'J + its correction',14.7,True,navy,174)
# The coastal comparison executes the grid choice. The historic harbor
# experiment with continuous refinements used the J-PAR arm only.
flow(697,239,697,260)
box(435,261,354,87,ice,line)
lab(612,284,'Coastal execution',15.5,True)
lab(612,307,'Apply the grid choice for 5 s',14.3,False,navy,342)
lab(612,329,'Recompute from the next observation',14.3,False,navy,342)
flow(435,305,406,305)
box(31,261,374,87,white,navy)
profile(48,319,22)
lab(258,284,'Simulated I-BOAT',15.5,True)
lab(258,307,'Fossen 6-DOF model at 20 Hz',14.3,False,navy,283)
lab(258,329,'Rudder and wingsail flap',14.3,False,navy,283)
path([(31,305),(9,305),(9,54),(30,54)],navy,2.1,True)

# The matched pretraining intervention is deliberately outside feedback.
box(5,367,784,104,white,line,1.15)
box(5,367,784,64,mint,teal,1.2)
lab(79,393,'SAIL-JEPA',15.8,True,teal)
lab(79,414,'v1.1',15.8,True,teal)
path([(151,378),(151,420)],teal,1)
for x,title,sub,w in [(258,'Lite + Slow SVReg','J-PAR weights = 0',193),
                      (466,'PH metric','Fit latent dynamics',176),
                      (674,'PH PSD','Fit heads, then tune drift',221)]:
    lab(x,392,title,15,True,teal,w)
    lab(x,414,sub,14,False,navy,w)
flow(347,398,373,398,teal)
flow(551,398,577,398,teal)
lab(24,457,'J-PAR ablation',14.4,True,orange,145,'left')
lab(160,457,'Set local and paired weights to 5 × 10⁻⁵ each and refit all stages.',14.3,False,navy,606,'left')
c.showPage()
c.save()

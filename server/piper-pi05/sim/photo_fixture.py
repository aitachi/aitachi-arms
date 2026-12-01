"""Photo-derived geometry, in metres. X follows strip length, Y follows strip width."""
import math
import numpy as np

PITCH=.0127
THICK=.00145  # assumed blade stock
BLADE=.0064
LENGTH=.0165
OPEN=(.0023,.0075)  # straight effective mouth; shutter not simulated
ZTIP=.155
SLAB=.015  # unconstrained by face photographs
PINS=(-PITCH/2,PITCH/2)

def plug():
    return [([.003,.014,ZTIP-LENGTH-.035],[.028,.052,.070],".07 .07 .08 1")]+[
        ([x,0,ZTIP-LENGTH/2],[THICK,BLADE,LENGTH],".72 .74 .73 1") for x in PINS]

def features():
    for row in (-.0415,0,.0415):
        for x in PINS:
            yield row+x,0,*OPEN,0.
            yield row+x,-.0247,*OPEN,0.
        yield row,-.0247,*OPEN,0.
        for sign in (-1,1):
            yield row+sign*.0065,-.039,*OPEN,sign*math.radians(30)

def panels():
    # Scan bands are exact for parallel slots and step the six diagonal slots at 0.4 mm.
    xmin,xmax=-.073,.110
    ymin,ymax=-.0565,.0165
    holes=[]
    for x,y,a,b,theta in features():
        if not theta:
            holes.append((x-a/2,x+a/2,y-b/2,y+b/2))
            continue
        for j in range(20):
            along=b*((j+.5)/20-.5)
            cx=x+along*math.sin(theta)
            cy=y+along*math.cos(theta)
            holes.append((cx-a/(2*math.cos(theta)),cx+a/(2*math.cos(theta)),cy-b*math.cos(theta)/40,cy+b*math.cos(theta)/40))
    ys=sorted({ymin,ymax,*(q for h in holes for q in h[2:])})
    for low,high in zip(ys,ys[1:]):
        if high-low<1e-9:continue
        mid=(low+high)/2
        cursor=xmin
        for l,r,_,_ in sorted(h for h in holes if h[2]<mid<h[3]):
            if l>cursor+1e-9:yield cursor,l,low,high
            cursor=max(cursor,r)
        if xmax>cursor:yield cursor,xmax,low,high

def fits(local,orientation):
    for x in PINS:
        corners=np.array([[x+dx,dy,0] for dx in (-THICK/2,THICK/2) for dy in (-BLADE/2,BLADE/2)])
        projected=(corners@orientation.T+local)[:,:2]-[x,0]
        if (np.abs(projected)>=np.array(OPEN)/2).any():return False
    return True

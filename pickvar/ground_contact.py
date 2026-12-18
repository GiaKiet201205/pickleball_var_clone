"""Ground evidence is separate from a turn in a two-dimensional trajectory."""
import bisect
import cv2
import numpy as np


def ball_hidden_by_person(point,bbox,kpts=None):
    """True only when the ball is plausibly in the air against the player's body/hand.

    The old test used the bbox widened by 25-30% on each side and everything above
    30% of its height from the bottom. A foreground player in a baseline view has a
    huge bbox, so that region also covered floor bounces landing beside the feet
    (the ball is higher in the image because it is farther from the camera, not
    because it is airborne). Use the body box itself plus a reach around the hands;
    anything outside is a floor candidate and goes on to the trajectory tests.
    """
    x,y=float(point[0]),float(point[1]);a,b,c,d=map(float,bbox)
    w,h=max(c-a,1.),max(d-b,1.)
    k=np.asarray(kpts,float) if kpts is not None else np.empty((0,3))
    if k.shape==(17,3):
        valid=lambda i: k[i,2]>=.5 and np.isfinite(k[i]).all() and np.any(k[i,:2])
        wrists=[np.hypot(x-k[i,0],y-k[i,1]) for i in (9,10) if valid(i)]
        ankles=[(np.hypot(x-k[i,0],y-k[i,1]),k[i,1]) for i in (15,16) if valid(i)]
        # An observed hand at the ball still wins over an ankle exemption.
        # A loose body box alone must not veto floor beside an observed foot.
        strong_hand=bool(wrists and min(wrists)<=max(4.,.045*h))
        if any(dist<=max(6.,.18*h) and y>=ay-.12*h for dist,ay in ankles) and not strong_hand:
            return False
        torso=np.float32([k[i,:2] for i in (5,6,12,11)])
        if all(valid(i) for i in (5,6,11,12)) and abs(cv2.contourArea(torso))>max(4.,.005*w*h):
            from .contact_context import upper_body_overlap
            if wrists and min(wrists)<=max(8.,.10*max(w,h)):
                return True
            return upper_body_overlap((x,y),[dict(bbox=bbox,kpts=k)],ball_radius=2.)
    if a-.05*w<=x<=c+.05*w and b-.10*h<=y<d-.30*h:return True
    size=max(w,h)
    for index in (9,10):
        if kpts is not None and len(kpts)>index and kpts[index][2]>=.5:
            if np.hypot(x-kpts[index][0],y-kpts[index][1])<=max(8.,.10*size):return True
    return False


def ball_blur_axis(frame,point):
    """Measure an elongated ball image; a round/occluded blob has no axis."""
    x,y=map(int,map(round,point));left,top=max(0,x-26),max(0,y-26)
    patch=frame[top:y+27,left:x+27]
    if not patch.size:return None
    hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,(18,50,140),(85,255,255))|cv2.inRange(hsv,(0,0,205),(179,60,255))
    n,labels,stats,centres=cv2.connectedComponentsWithStats(mask)
    candidates=[i for i in range(1,n) if 4<=stats[i,4]<=500 and np.linalg.norm(centres[i]-[x-left,y-top])<18]
    if not candidates:return None
    i=min(candidates,key=lambda i:np.linalg.norm(centres[i]-[x-left,y-top]))
    yy,xx=np.nonzero(labels==i);cov=np.cov(np.column_stack([xx,yy]).T)
    values,vectors=np.linalg.eigh(cov)
    aspect=float(np.sqrt(max(values[-1],.01)/max(values[0],.25)))
    return dict(axis=vectors[:,-1].tolist(),aspect=aspect) if aspect>=1.6 else None


def ball_shadow(frame,point):
    """Find a compact ball and nearby compact shadow, not a player's shadow."""
    x,y=map(int,map(round,point));pad=45
    left,top=max(0,x-pad),max(0,y-pad)
    patch=frame[top:min(frame.shape[0],y+pad+1),left:min(frame.shape[1],x+pad+1)]
    if min(patch.shape[:2],default=0)<10:return None
    hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
    yellow=cv2.bitwise_or(cv2.inRange(hsv,(18,35,120),(85,255,255)),
                         cv2.inRange(hsv,(0,0,205),(179,65,255)))
    n,labels,stats,centres=cv2.connectedComponentsWithStats(yellow)
    balls=[i for i in range(1,n) if 3<=stats[i,4]<=450 and np.linalg.norm(centres[i]-[x-left,y-top])<8]
    if not balls:
        # A green floor can be inside the same broad hue range as the ball.
        # Split a compact contrasting object from that large surface region.
        floor=np.median(hsv.reshape(-1,3),axis=0)
        hd=np.abs(hsv[:,:,0].astype(float)-floor[0]);hd=np.minimum(hd,180-hd)
        contrast=(hsv[:,:,2].astype(float)>floor[2]+18)|(np.abs(hsv[:,:,1].astype(float)-floor[1])>40)|(hd>12)
        n,labels,stats,centres=cv2.connectedComponentsWithStats(((yellow>0)&contrast).astype(np.uint8))
        balls=[i for i in range(1,n) if 3<=stats[i,4]<=450 and np.linalg.norm(centres[i]-[x-left,y-top])<8]
    if not balls:return None
    index=min(balls,key=lambda i:np.linalg.norm(centres[i]-[x-left,y-top]))
    centre=centres[index];area=stats[index,4];radius=max(1.5,min(12.,np.sqrt(area/np.pi)))
    gray=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
    cx,cy=int(round(centre[0])),int(round(centre[1]))
    local=gray[max(0,cy-20):cy+21,max(0,cx-20):cx+21]
    background=float(np.median(local if local.size else gray))
    if background<30:return None
    dark=(gray<background*.80).astype(np.uint8)
    n,_,stats,centres=cv2.connectedComponentsWithStats(dark)
    shadows=[i for i in range(1,n) if 2<=stats[i,4]<=max(12,area*4) and
             radius*.6<np.linalg.norm(centres[i]-centre)<min(40,radius*12)]
    if not shadows:return None
    shadow=min(shadows,key=lambda i:np.linalg.norm(centres[i]-centre))
    vector=centres[shadow]-centre
    return {'distance':float(np.linalg.norm(vector)),'radius':radius,'vector':vector}


def shadow_contact_evidence(samples):
    if len(samples)!=3 or any(s is None for s in samples):return 'unconfirmed'
    before,current,after=samples
    # Same illumination direction, approaching contact then separating. A
    # permanently adjacent dark outline does not prove a floor bounce.
    vectors=[s['vector'] for s in samples]
    if np.dot(vectors[0],vectors[2])<=0:return 'unconfirmed'
    r=current['radius'];d=current['distance']
    if d<=r*2 and min(before['distance'],after['distance'])>=d+r*1.2:return 'confirmed'
    if d>r*4 and min(before['distance'],after['distance'])>r*3:return 'airborne'
    return 'unconfirmed'


def verify_ground_contacts(video,events,ball,players,fps,view,visual_samples=None):
    measured={b['f']:b for b in ball if b.get('state')=='det'}
    keys=sorted(players);hits=[e['frame_exact'] for e in events if e['type']=='hit']
    cap=None;verified=[]
    try:
        for event in events:
            if event['type']!='bounce':verified.append(event);continue
            item=dict(event);item['ground_contact']='unconfirmed';f=round(item['frame_exact'])
            item['ground_evidence']='trajectory_only'
            if any(abs(f-h)<=max(3,round(fps*.1)) for h in hits):
                item.update(ground_evidence='near_racket_contact')
            if view=='side' and keys:
                index=bisect.bisect_left(keys,f)
                options=[k for k in keys[max(0,index-1):index+1] if abs(k-f)<=2]
                for key in options:
                    for p in players[key]:
                        if ball_hidden_by_person(item['image_xy'],p['bbox'],p.get('kpts')):
                            item.update(ground_contact='rejected',ground_evidence='airborne_near_player')
            if item['ground_contact']=='unconfirmed':
                delta=max(2,round(fps*.07));samples=[]
                for number in (f-delta,f,f+delta):
                    if visual_samples is not None:
                        samples.append(visual_samples.get(number));continue
                    point=measured.get(number)
                    if point is None:samples.append(None);continue
                    if cap is None:cap=cv2.VideoCapture(str(video))
                    cap.set(cv2.CAP_PROP_POS_FRAMES,number);ok,frame=cap.read()
                    samples.append(ball_shadow(frame,[point['x'],point['y']]) if ok else None)
                evidence=shadow_contact_evidence(samples)
                if evidence=='confirmed':
                    item.update(ground_contact='confirmed',ground_evidence='shadow_convergence',ground_frame=f,
                                ground_time=measured.get(f,{}).get('t',f/fps))
                elif evidence=='airborne':item.update(ground_contact='rejected',ground_evidence='separated_shadow')
            if item['ground_contact']!='confirmed':
                for name in ('verdict','signed_dist_m','close_call'):item.pop(name,None)
                item['needs_review']=True
            verified.append(item)
    finally:
        if cap is not None:cap.release()
    return verified


def shadow_landings(ball,visual_samples,fps):
    """Direct contact evidence can exist without an image-y reversal."""
    measured={p['f']:p for p in ball if p.get('state')=='det'}
    contacts=[]
    for f,point in measured.items():
        for delta in sorted({1,max(2,round(fps*.07))}):
            before,after=measured.get(f-delta),measured.get(f+delta)
            if before is None or after is None or not before['seg']==point['seg']==after['seg']:continue
            if after.get('t',(f+delta)/fps)-before.get('t',(f-delta)/fps)>.45:continue
            samples=[visual_samples.get(k) for k in (f-delta,f,f+delta)]
            if shadow_contact_evidence(samples)!='confirmed':continue
            contacts.append(dict(type='bounce',source='shadow_convergence',frame=round(f),frame_exact=float(f),
                                 t=point.get('t',f/fps),ground_time=point.get('t',f/fps),ground_frame=f,
                                 image_xy=[point['x'],point['y']],ground_contact='confirmed',
                                 ground_evidence='shadow_convergence',confidence='high'))
            break
    return contacts

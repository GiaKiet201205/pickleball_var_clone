"""Court geometry from painted lines, independent of playing-surface color.

Automatic projections are estimates, not manually confirmed calibration.
"""
from dataclasses import dataclass
import cv2
import numpy as np
from .court import COURT_W,COURT_L,NET_Y,NVZ_Y0,NVZ_Y1,CourtHomography


@dataclass
class DetectedCourt:
    corners: np.ndarray  # far-left, far-right, near-right, near-left
    quality: float
    supports: dict
    pixel_uncertainty: float = 4.

    def projection(self):
        target=np.float32([[0,COURT_L],[COURT_W,COURT_L],[COURT_W,0],[0,0]])
        matrix=cv2.getPerspectiveTransform(self.corners.astype(np.float32),target)
        h=CourtHomography(matrix,meta={'source':'automatic_white_lines','scope':'near',
                                      'quality':self.quality,'supports':self.supports})
        net=h.court_to_image([[0,NET_Y],[COURT_W,NET_Y]])
        span=max(1.,float(np.linalg.norm(net[1]-net[0])))
        h.meta['uncertainty_m']=max(.04,min(.35,self.pixel_uncertainty*COURT_W/span))
        return h


def detect_court_from_lines(frame,view='side'):
    overhead=view in ('top','topdown')
    if not overhead:
        lateral=detect_side_on_court(frame)
        if lateral is not None:return lateral
        if side_on_net(frame):return None
    detected=_detect_baseline_lines(frame,view)
    if detected is None and not overhead:
        # Broadcast shadows tint and darken the far baseline. Retry the
        # paint mask, retaining every geometric/kitchen support check.
        for shadow_mask in ((110,110),(120,130),(110,150)):
            candidate=_detect_baseline_lines(frame,view,shadow_lines=shadow_mask)
            if candidate is not None and (detected is None or candidate.quality>detected.quality):detected=candidate
            if detected is not None and detected.quality>=.9:break
    return detected


def _detect_baseline_lines(frame,view='side',shadow_lines=False):
    overhead=view in ('top','topdown')
    height0,width0=frame.shape[:2]
    scale=min(1.,800/width0)
    image=cv2.resize(frame,None,fx=scale,fy=scale)
    height,width=image.shape[:2]
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    contrast=cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,np.ones((15,15),np.uint8))
    value,saturation=shadow_lines if shadow_lines else (145,80)
    paint=cv2.inRange(hsv,(0,0,value),(179,saturation,255))
    paint[contrast<10]=0
    lines=cv2.HoughLinesP(paint,1,np.pi/720,max(15,round(width*.03)),
                         minLineLength=max(25,round(width*.075)),maxLineGap=max(10,round(width*.04)))
    if lines is None:return None
    horizontal=[];sides=[]
    for x1,y1,x2,y2 in np.asarray(lines).reshape(-1,4).astype(float):
        dx,dy=x2-x1,y2-y1
        if abs(dx)>width*.10 and abs(dy)<abs(dx)*.12:
            a=dy/dx;b=y1-a*x1;cy=a*width/2+b
            if height*(.02 if overhead else .16)<cy<height*.96:horizontal.append((a,b,abs(dx)))
        if abs(dy)>height*.12 and ((abs(dx/dy)<.4) if overhead else (.12<abs(dx/dy)<1.8)):
            a=dx/dy;b=x1-a*y1;cx=a*height*.85+b
            if -width*.1<cx<width*1.1:sides.append((a,b,abs(dy)))
    def cluster(entries,axis):
        groups=[]
        for a,b,length in sorted(entries,key=lambda p:p[2],reverse=True):
            value=a*axis+b
            if any(abs(value-(g[0]*axis+g[1]))<3 and abs(a-g[0])<.05 for g in groups):continue
            groups.append((a,b,length))
        return groups
    horizontal=cluster(horizontal,width/2)
    sides=cluster(sides,height*.85)
    near=[line for line in horizontal if line[0]*width/2+line[1]>height*.58][:8]
    far=[line for line in horizontal if line[0]*width/2+line[1]<height*.56][:18]
    left=[line for line in sides if (overhead or line[0]<-.12) and line[0]*height*.85+line[1]<width*.48][:8]
    right=[line for line in sides if (overhead or line[0]>.12) and line[0]*height*.85+line[1]>width*.52][:8]
    if not near or not far or not left or not right:return None
    supported=cv2.dilate(paint,np.ones((5,5),np.uint8))
    def intersection(horizontal,side):
        a,b,_=horizontal;c,d,_=side
        denom=1-a*c
        if abs(denom)<1e-5:return None
        y=(a*d+b)/denom
        return np.array([c*y+d,y],np.float32)
    samples=np.linspace(0.,1.,100)[:,None]
    def support(a,b):
        points=a+(b-a)*samples
        valid=(points[:,0]>=0)&(points[:,0]<width)&(points[:,1]>=0)&(points[:,1]<height)
        if valid.mean()<.95:return 0.
        pts=np.rint(points[valid]).astype(int)
        pts[:,0]=np.clip(pts[:,0],0,width-1);pts[:,1]=np.clip(pts[:,1],0,height-1)
        return float((supported[pts[:,1],pts[:,0]]>0).mean())
    best=None
    target=np.float32([[0,COURT_L],[COURT_W,COURT_L],[COURT_W,0],[0,0]])
    for bottom in near:
        for l in left:
            bl=intersection(bottom,l)
            for r in right:
                br=intersection(bottom,r)
                if bl is None or br is None:continue
                near_width=br[0]-bl[0]
                # Main baseline broadcasts can fill almost the entire frame.
                if not width*.35<near_width<width*(.95 if overhead else .995):continue
                if abs((bl[0]+br[0])/2-width/2)>width*.18:continue
                # The near edge is independent of every far candidate.
                near_support=support(br,bl)
                if near_support<.60:continue
                for top in far:
                    tl,tr=intersection(top,l),intersection(top,r)
                    if tl is None or tr is None:continue
                    far_width=tr[0]-tl[0]
                    if not ((.82<far_width/near_width<1.22) if overhead else (.20<far_width/near_width<.85)):continue
                    if overhead and not 1.5<(bl[1]+br[1]-tl[1]-tr[1])/2/near_width<3.2:continue
                    if (bl[1]+br[1]-tl[1]-tr[1])/2<height*.26:continue
                    corners=np.array([tl,tr,br,bl],np.float32)
                    if (corners[:,0].min()<0 or corners[:,0].max()>=width or corners[:,1].min()<height*(.02 if overhead else .1)
                            or corners[:,1].max()>=height*.96):continue
                    if not cv2.isContourConvex(corners.astype(np.int32)):continue
                    far_support=support(tl,tr)
                    if far_support<.40:continue
                    right_support=support(tr,br)
                    if right_support<.40:continue
                    left_support=support(bl,tl)
                    if left_support<.40:continue
                    outer=[far_support,right_support,near_support,left_support]
                    inverse=cv2.getPerspectiveTransform(target,corners)
                    def projected(points):
                        return cv2.perspectiveTransform(np.float32(points).reshape(-1,1,2),inverse).reshape(-1,2)
                    def world_support(a,b):
                        x,y=projected([a,b]);return support(x,y)
                    nvz_near=world_support([0,NVZ_Y0],[COURT_W,NVZ_Y0])
                    nvz_far=world_support([0,NVZ_Y1],[COURT_W,NVZ_Y1])
                    center_near=world_support([COURT_W/2,0],[COURT_W/2,NVZ_Y0])
                    if min(nvz_near,nvz_far)<.40 or center_near<.45:continue
                    values=outer+[nvz_near,nvz_far,center_near]
                    quality=float(np.mean(values))
                    if quality<.65:continue
                    if best is None or quality>best.quality:
                        pixel_error=(4+40*(1-quality))/scale if shadow_lines else 4/scale
                        best=DetectedCourt(corners/scale,quality,dict(zip(
                            ['far_baseline','right_sideline','near_baseline','left_sideline','near_kitchen','far_kitchen','near_center'],values)),pixel_error)
    return best


def detect_top_court(frame):
    """Near-parallel overhead outline, independently checked against paint."""
    # Overhead colored outlines are cheap to propose and independently checked
    # against all four painted boundaries. Use the line search when that fails.
    candidate=_top_outline(frame)
    return candidate if candidate is not None else detect_court_from_lines(frame,'topdown')


def _top_outline(frame):
    from .player_scene import PlayerScene
    scene=PlayerScene.from_frame(frame)
    if scene is None:return None
    corners=scene.corners
    far=np.linalg.norm(corners[1]-corners[0]);near=np.linalg.norm(corners[2]-corners[3])
    if not .82<far/max(near,1)<1.22:return None
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    white=cv2.inRange(hsv,(0,0,145),(179,90,255))
    radius=max(3,round(max(frame.shape[:2])/240))
    white=cv2.dilate(white,np.ones((2*radius+1,2*radius+1),np.uint8))
    supports={}
    for name,a,b in zip(('far_baseline','right_sideline','near_baseline','left_sideline'),corners,np.roll(corners,-1,axis=0)):
        pts=np.rint(np.linspace(a,b,150)).astype(int)
        pts[:,0]=np.clip(pts[:,0],0,frame.shape[1]-1);pts[:,1]=np.clip(pts[:,1],0,frame.shape[0]-1)
        supports[name]=float((white[pts[:,1],pts[:,0]]>0).mean())
    if min(supports.values())<.55:return None
    return DetectedCourt(corners,float(np.mean(list(supports.values()))),supports,float(radius))


def side_on_net(frame):
    """A long central net edge distinguishes a lateral view from a baseline."""
    height,width=frame.shape[:2];scale=min(1.,800/width)
    gray=cv2.cvtColor(cv2.resize(frame,None,fx=scale,fy=scale),cv2.COLOR_BGR2GRAY)
    h,w=gray.shape
    contrast=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((3,31),np.uint8))
    mask=((gray<85)&(contrast>15)).astype(np.uint8)*255
    mask[:round(h*.32)]=0;mask[:, :round(w*.32)]=0;mask[:,round(w*.68):]=0
    lines=cv2.HoughLinesP(mask,1,np.pi/720,35,minLineLength=round(h*.40),maxLineGap=round(h*.04))
    if lines is None:return False
    return any(abs(y2-y1)>h*.40 and max(y1,y2)>h*.8 and min(y1,y2)<h*.6 and abs(x2-x1)<abs(y2-y1)*.12
               for x1,y1,x2,y2 in np.asarray(lines).reshape(-1,4))


def detect_side_on_court(frame):
    """Fit visible kitchen intersections when baselines are outside the image.

    Use both full sidelines, both kitchen lines and the upright central net;
    never reinterpret a kitchen trapezoid as the full 44-foot court.
    """
    height0,width0=frame.shape[:2];scale=min(1.,800/width0)
    image=cv2.resize(frame,None,fx=scale,fy=scale);height,width=image.shape[:2]
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    paint=cv2.inRange(hsv,(0,0,145),(179,80,255))
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    contrast=cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,np.ones((15,15),np.uint8))
    paint[contrast<10]=0
    supported=cv2.dilate(paint,np.ones((5,5),np.uint8))
    dark_contrast=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((3,31),np.uint8))
    net_mask=cv2.dilate(((gray<85)&(dark_contrast>15)).astype(np.uint8),np.ones((7,9),np.uint8))
    lines=cv2.HoughLinesP(paint,1,np.pi/720,25,minLineLength=width*.12,maxLineGap=width*.025)
    if lines is None:return None
    horizontal=[];left=[];right=[]
    def support(a,b):
        pts=np.rint(np.linspace(a,b,150)).astype(int)
        if (pts[:,0].min()<0 or pts[:,0].max()>=width or pts[:,1].min()<0 or pts[:,1].max()>=height):return 0.
        return float(np.mean(supported[pts[:,1],pts[:,0]]>0))
    for x1,y1,x2,y2 in np.asarray(lines).reshape(-1,4).astype(float):
        dx,dy=x2-x1,y2-y1
        if abs(dx)>width*.12 and abs(dy)<abs(dx)*.1:
            a=dy/dx;b=y1-a*x1
            if height*.35<a*width/2+b<height*.95 and support([width*.03,a*width*.03+b],[width*.97,a*width*.97+b])>.75:
                if not any(abs(b-other[1])<4 for other in horizontal):horizontal.append((a,b))
        if abs(dy)>height*.12 and .12<abs(dx/dy)<1.8:
            a=dx/dy;b=x1-a*y1;end=a*height*.85+b
            if a<-.12 and width*.05<end<width*.48:left.append((a,b))
            if a>.12 and width*.52<end<width*.95:right.append((a,b))
    def intersection(h,s):
        a,b=h;c,d=s;y=(a*d+b)/(1-a*c);return np.float32([c*y+d,y])
    best=None
    # x is court width (camera-facing sideline x=0); y runs along the
    # length, from the left team to the right team in this lateral view.
    kitchen=np.float32([[COURT_W,NVZ_Y0],[COURT_W,NVZ_Y1],[0,NVZ_Y1],[0,NVZ_Y0]])
    for top in horizontal:
        for bottom in horizontal:
            if bottom[1]-top[1]<height*.25:continue
            for l in left[:15]:
                for r in right[:15]:
                    tl,tr,br,bl=intersection(top,l),intersection(top,r),intersection(bottom,r),intersection(bottom,l)
                    near=br[0]-bl[0];far=tr[0]-tl[0]
                    if not width*.25<near<width*.95 or not .12<far/near<.8:continue
                    points=np.array([tl,tr,br,bl],np.float32)
                    values=[support(tl,tr),support(tr,br),support(br,bl),support(bl,tl)]
                    if min(values)<.7:continue
                    net_bottom=(bl+br)/2;net_top=(tl+tr)/2
                    # The observed central net must bisect the two kitchen edges.
                    if abs(net_bottom[0]-width/2)>width*.12 or abs(net_top[0]-width/2)>width*.12:continue
                    net_points=np.rint(np.linspace(net_top,net_bottom,100)).astype(int)
                    if (net_points.min()<0 or net_points[:,0].max()>=width or net_points[:,1].max()>=height):continue
                    if np.mean(net_mask[net_points[:,1],net_points[:,0]]>0)<.45:continue
                    inverse=cv2.getPerspectiveTransform(kitchen,points)
                    corners=cv2.perspectiveTransform(np.float32([[[0,COURT_L],[COURT_W,COURT_L],[COURT_W,0],[0,0]]]),inverse)[0]
                    quality=float(np.mean(values))
                    if best is None or quality>best.quality:
                        best=DetectedCourt(corners/scale,quality,dict(side_on=True,kitchen_edges=quality),4/scale)
    return best

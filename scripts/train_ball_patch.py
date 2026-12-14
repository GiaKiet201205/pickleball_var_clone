"""Run python -m scripts.train_ball_patch from repo root (requires scikit-learn)."""
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from pickvar.ball_patch import features


def examples(split):
    root = Path('data/dataset/ball_all_video')
    rng = np.random.default_rng(42)
    for path in sorted((root/'images'/split).glob('side*.jpg')):
        lines = (root/'labels'/split/(path.stem+'.txt')).read_text().splitlines()
        if not lines:
            continue
        frame = cv2.imread(str(path))
        h, w = frame.shape[:2]
        centers = np.array([list(map(float, row.split()[1:3])) for row in lines]) * [w,h]
        for x,y in centers:
            yield features(frame,x,y), 1
        # Sample bright small details such as shoes, markings and logos.
        gray = cv2.resize(frame, (640,360)).max(axis=2)
        ys,xs = np.where((gray > 140) & (gray == cv2.dilate(gray,np.ones((5,5),np.uint8))))
        for i in rng.permutation(len(xs))[:8]:
            x,y = (xs[i]+.5)*w/640, (ys[i]+.5)*h/360
            if np.min(np.linalg.norm(centers-[x,y],axis=1)) > .02*w:
                yield features(frame,x,y), 0


if __name__ == '__main__':
    cv2.setNumThreads(1)
    X,y = zip(*examples('train'))
    model = LogisticRegression(C=.02,class_weight='balanced',max_iter=500).fit(X,y)
    print('train',len(y),sum(y))
    X,y = zip(*examples('val'))
    scores = model.decision_function(X)
    print('validation',len(y),sum(y),'AUC',roc_auc_score(y,scores))
    for c in (0,1):
        print(c,np.percentile(scores[np.array(y)==c],[10,50,75,90,95,99]))
    weights = np.r_[model.coef_[0],model.intercept_].round(8)
    Path('pickvar/ball_patch.json').write_text(json.dumps(weights.tolist())+'\n')

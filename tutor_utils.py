import numpy as np
from scipy.sparse import hstack, csr_matrix

def option_features(sim_vec, opt_vec, questions, options, supports):
    Q = sim_vec.transform(questions); O = sim_vec.transform(options); S = sim_vec.transform(supports)
    cos_qo = np.asarray(Q.multiply(O).sum(1)).ravel()
    cos_so = np.asarray(S.multiply(O).sum(1)).ravel()
    in_sup = np.array([float(o.lower() in s.lower()) if o.strip() else 0.0 for o, s in zip(options, supports)])
    def ov(o, s):
        a = set(o.lower().split()); b = set(s.lower().split())
        return len(a & b) / max(1, len(a))
    overlap = np.array([ov(o, s) for o, s in zip(options, supports)])
    len_c = np.log1p([len(o) for o in options])
    len_w = np.log1p([len(o.split()) for o in options])
    num = np.c_[cos_qo, cos_so, in_sup, overlap, len_c, len_w]
    return hstack([opt_vec.transform(options), csr_matrix(num)]).tocsr()

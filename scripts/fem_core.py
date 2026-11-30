"""Small 2D P1 elasticity solver and image-domain mesh, using compiled sparse solves."""
from __future__ import annotations
import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse.csgraph import connected_components
from matplotlib.tri import Triangulation


def polygon_distance(points, polygon):
    """Unsigned Euclidean distance to polygon segments (not just vertices)."""
    a = polygon; v = np.roll(a, -1, axis=0)-a
    delta = points[:, None]-a
    t = np.clip(np.sum(delta*v, axis=2)/np.sum(v*v, axis=1), 0, 1)
    return np.sqrt(np.min(np.sum((delta-t[..., None]*v)**2, axis=2), axis=1))


def image_mesh(mask, spacing=24., boundary_spacing=12.):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Empty tissue domain")
    contour = max(contours, key=cv2.contourArea)
    polygon = cv2.approxPolyDP(contour, 1.25, True)[:, 0].astype(float)+.5
    boundary = []
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        count = max(1, int(np.ceil(np.linalg.norm(b-a)/boundary_spacing)))
        boundary.extend(a+np.arange(count)[:, None]/count*(b-a))
    boundary = np.array(boundary)
    yy, xx = np.mgrid[spacing/2:512:spacing, spacing/2:512:spacing]
    interior = np.c_[xx.ravel(), yy.ravel()]
    p32 = polygon.astype(np.float32)
    inside = np.array([cv2.pointPolygonTest(p32, tuple(p), False) > 0 for p in interior])
    interior = interior[inside & (polygon_distance(interior, polygon) > boundary_spacing*.65)]
    nodes = np.r_[boundary, interior]
    triangles = Delaunay(nodes).simplices
    # Dense barycentric sampling rejects triangles bridging the concave exterior.
    bary = np.array([[a/8, b/8, 1-(a+b)/8] for a in range(9) for b in range(9-a)])
    sample = np.einsum('sk,ekd->esd', bary, nodes[triangles])
    keep = np.array([all(cv2.pointPolygonTest(p32, tuple(p), True) >= -.01 for p in row) for row in sample])
    triangles = triangles[keep]
    used, inverse = np.unique(triangles, return_inverse=True)
    nodes, triangles = nodes[used], inverse.reshape(-1, 3)
    cross = np.linalg.det(nodes[triangles[:, 1:]]-nodes[triangles[:, :1]])
    neg = cross < 0
    triangles[neg] = triangles[neg][:, [0, 2, 1]]
    edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    boundary_edges = edges[counts == 1]
    boundary_ids = np.unique(boundary_edges)
    adjacency = sparse.coo_matrix((np.ones(len(edges)*2),
                                  (edges.ravel(), edges[:, ::-1].ravel())), shape=(len(nodes), len(nodes))).tocsr()
    if connected_components(adjacency)[0] != 1 or len(nodes)-len(edges)+len(triangles) != 1:
        raise ValueError("Mesh is disconnected or has a hole")
    if not np.all(np.bincount(boundary_edges.ravel(), minlength=len(nodes))[boundary_ids] == 2):
        raise ValueError("Non-manifold boundary")
    area = np.linalg.det(nodes[triangles[:, 1:]]-nodes[triangles[:, :1]]).sum()/2
    polygon_area = cv2.contourArea(p32)
    if abs(area-polygon_area)/polygon_area > .005:
        raise ValueError("Triangulation failed to cover polygon")
    return dict(nodes=nodes, triangles=triangles, boundary=boundary_ids,
                boundary_edges=boundary_edges, polygon=polygon, edges=edges,
                polygon_area_px2=polygon_area, mesh_area_px2=area, spacing_px=spacing)


def observation_matrix(mesh, points):
    nodes, tri = mesh['nodes'], mesh['triangles']
    finder = Triangulation(nodes[:, 0], nodes[:, 1], tri).get_trifinder()
    elements = finder(points[:, 0], points[:, 1])
    inside = elements >= 0; ids = np.flatnonzero(inside); t = tri[elements[inside]]
    design = np.concatenate([np.ones((len(t), 3, 1)), nodes[t]], axis=2)
    bary = np.einsum('ni,nij->nj', np.c_[np.ones(len(ids)), points[ids]], np.linalg.inv(design))
    if len(bary) and (bary.min() < -1e-9 or bary.max() > 1+1e-9):
        raise ValueError("Invalid barycentric coordinates")
    h = sparse.coo_matrix((bary.ravel(), (np.repeat(ids, 3), t.ravel())),
                          shape=(len(points), len(nodes))).tocsr()
    return h, inside, elements


def element_geometry(mesh):
    x = mesh['nodes'][mesh['triangles']]
    design = np.concatenate([np.ones((*x.shape[:2], 1)), x], axis=2)
    grad = np.linalg.inv(design)[:, 1:, :].transpose(0, 2, 1)
    area = np.linalg.det(x[:, 1:]-x[:, :1])/2
    if np.any(area <= 0):
        raise ValueError("Inverted reference triangle")
    b = np.zeros((len(x), 3, 6))
    b[:, 0, 0::2] = grad[:, :, 0]; b[:, 1, 1::2] = grad[:, :, 1]
    b[:, 2, 0::2] = grad[:, :, 1]; b[:, 2, 1::2] = grad[:, :, 0]
    dofs = (2*mesh['triangles'][..., None]+np.arange(2)).reshape(-1, 6)
    return area, grad, b, dofs


def elasticity_matrix(nu=.3, plane='stress'):
    if not -1 < nu < .5:
        raise ValueError("Poisson ratio outside stable elastic range")
    if plane == 'stress':
        return np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1-nu)/2]])/(1-nu*nu)
    if plane == 'strain':
        return np.array([[1-nu, nu, 0], [nu, 1-nu, 0], [0, 0, (1-2*nu)/2]])/((1+nu)*(1-2*nu))
    raise ValueError(plane)


class Elasticity:
    """Reference-configuration, small-strain elasticity with measured Dirichlet BCs.

    E and thickness are dimensionless unity; no absolute force/stress is inferred.
    One sparse factorization serves every acquired frame for each material model.
    """
    def __init__(self, mesh, nu=.3, plane='stress', regions=None):
        self.mesh = mesh; self.area, self.grad, b, self.dofs = element_geometry(mesh)
        self.d = elasticity_matrix(nu, plane)
        self.element_k = np.einsum('eai,ab,ebj,e->eij', b, self.d, b, self.area)
        self.ndof = 2*len(mesh['nodes'])
        self.fixed = (2*mesh['boundary'][:, None]+np.arange(2)).ravel()
        self.free = np.setdiff1d(np.arange(self.ndof), self.fixed)
        self.rows = np.repeat(self.dofs, 6, axis=1).ravel()
        self.cols = np.tile(self.dofs, (1, 6)).ravel()
        if regions is None:
            regions = np.zeros(len(self.area), int)
        self.regions = regions
        self.parts = [self.assemble((regions == k).astype(float)) for k in range(regions.max()+1)]

    def assemble(self, modulus):
        return sparse.coo_matrix(((self.element_k*modulus[:, None, None]).ravel(), (self.rows, self.cols)),
                                 shape=(self.ndof, self.ndof)).tocsc()

    def solve(self, boundary_u, moduli=None, sensitivities=None):
        # boundary_u: boundary node x acquired time x coordinate
        if moduli is None:
            moduli = np.ones(len(self.parts))
        k = sum(float(v)*p for v, p in zip(moduli, self.parts))
        u = np.zeros((self.ndof, boundary_u.shape[1]))
        u[self.fixed] = boundary_u.transpose(0, 2, 1).reshape(len(self.fixed), -1)
        lu = splu(k[self.free][:, self.free])
        u[self.free] = lu.solve(-k[self.free][:, self.fixed]@u[self.fixed])
        residual = k[self.free]@u
        scale = max(float(np.abs(k[self.free][:, self.fixed]@u[self.fixed]).max()), 1.)
        equilibrium = float(np.abs(residual).max())/scale
        if equilibrium > 1e-9:
            raise ArithmeticError("FE equilibrium residual too large")
        deriv = None
        if sensitivities is not None:
            rhs = []
            for j in range(sensitivities.shape[1]):
                dk = sum(float(moduli[r]*sensitivities[r, j])*p for r, p in enumerate(self.parts))
                rhs.append(-(dk[self.free]@u))
            stacked = lu.solve(np.concatenate(rhs, axis=1))
            deriv = np.zeros((sensitivities.shape[1], self.ndof, u.shape[1]))
            for j, block in enumerate(np.split(stacked, sensitivities.shape[1], axis=1)):
                deriv[j, self.free] = block
            deriv = deriv.reshape(len(deriv), -1, 2, u.shape[1]).transpose(0, 1, 3, 2)
        return u.reshape(-1, 2, u.shape[1]).transpose(0, 2, 1), deriv, equilibrium


def point_prediction(h, u):
    return (h@u.reshape(len(u), -1)).reshape(h.shape[0], *u.shape[1:])


def stvk_state(model, displacement, tangent=True):
    """2D St Venant-Kirchhoff energy, exact residual and material/geometric tangent.

    This is a finite-deformation sensitivity model with the same 2D elastic
    constants, not a measured biological constitutive law or a full 3D model.
    """
    nodes = model.mesh['nodes']+displacement
    f = np.einsum('eai,eaj->eij', nodes[model.mesh['triangles']], model.grad)
    if np.any(np.linalg.det(f) <= 0):
        return np.inf, None, None
    green = .5*(f.transpose(0, 2, 1)@f-np.eye(2))
    lam, mu = model.d[0, 1], model.d[2, 2]
    second = lam*np.trace(green, axis1=1, axis2=2)[:, None, None]*np.eye(2)+2*mu*green
    first = f@second
    energy = .5*np.einsum('eij,eij,e->', green, second, model.area)
    local = np.einsum('eij,eaj,e->eai', first, model.grad, model.area).reshape(-1, 6)
    residual = np.bincount(model.dofs.ravel(), weights=local.ravel(), minlength=model.ndof)
    k = None
    if tangent:
        eye = np.eye(2)
        c = lam*np.einsum('ij,kl->ijkl', eye, eye)+mu*(np.einsum('ik,jl->ijkl', eye, eye)+np.einsum('il,jk->ijkl', eye, eye))
        a = np.einsum('ik,elj->eijkl', eye, second)+np.einsum('eim,mjln,ekn->eijkl', f, c, f)
        local_k = np.einsum('eaj,eijkl,ebl,e->eaibk', model.grad, a, model.grad, model.area).reshape(-1, 6, 6)
        k = sparse.coo_matrix((local_k.ravel(), (model.rows, model.cols)), shape=(model.ndof, model.ndof)).tocsc()
    return float(energy), residual, k


def solve_stvk(model, boundary_u, initial):
    result = initial.copy(); iterations = []; errors = []
    for t in range(initial.shape[1]):
        u = initial[:, t].copy().ravel()
        fixed = boundary_u[:, t].ravel(); u[model.fixed] = fixed
        for iteration in range(30):
            energy, force, k = stvk_state(model, u.reshape(-1, 2))
            scale = max(np.abs(force[model.fixed]).max(), 1.)
            error = np.abs(force[model.free]).max()/scale
            if error < 1e-9:
                break
            step = splu(k[model.free][:, model.free]).solve(-force[model.free])
            slope = force[model.free]@step
            if slope >= 0:
                raise ArithmeticError('Non-descent finite-deformation Newton step')
            alpha = 1.
            while alpha >= 2**-20:
                trial = u.copy(); trial[model.free] += alpha*step
                next_energy, _, _ = stvk_state(model, trial.reshape(-1, 2), False)
                # Summed element energies lose more absolute precision than the
                # force residual near convergence. Keep a relative roundoff
                # allowance; acceptance still requires the force test above.
                if next_energy <= energy+1e-4*alpha*slope+1e-11*max(1., abs(energy)):
                    u = trial; break
                alpha *= .5
            else:
                raise ArithmeticError(f'Finite-deformation line search failed: frame={t}, iteration={iteration}, residual={error}, energy={energy}, slope={slope}')
        else:
            raise ArithmeticError('Finite-deformation solve did not converge')
        result[:, t] = u.reshape(-1, 2); iterations.append(iteration); errors.append(error)
    return result, dict(maximum_iterations=max(iterations), mean_iterations=float(np.mean(iterations)),
                        maximum_relative_equilibrium_residual=max(errors))


def deformations(mesh, positions):
    """Finite Green strain for display/diagnostics, not the linear constitutive law."""
    _, grad, _, _ = element_geometry(mesh)
    f = np.einsum('etka,ekb->etab', positions[mesh['triangles']].transpose(0, 2, 1, 3), grad)
    e = .5*(f.swapaxes(-1, -2)@f-np.eye(2))
    return dict(F=f, green=e, area_change=np.linalg.det(f)-1,
                rotation=np.arctan2(f[..., 1, 0]-f[..., 0, 1], f[..., 0, 0]+f[..., 1, 1]),
                strain_norm=np.linalg.norm(e, axis=(-2, -1)))


def rigid_frame(reference, positions, good, support):
    """Fit rigid motion using boundary-support observations only."""
    rotations, offsets, residual = [], [], np.zeros_like(positions)
    for t in range(positions.shape[1]):
        use = support & good[:, t]
        if use.sum() < 12:
            raise ValueError("Too few boundary tracks for rigid frame")
        x, y = reference[use], positions[use, t]
        xm, ym = x.mean(0), y.mean(0)
        a, _, bt = np.linalg.svd((x-xm).T@(y-ym))
        correction = np.diag([1., np.linalg.det(a@bt)])
        r = a@correction@bt; shift = ym-xm@r
        rotations.append(r); offsets.append(shift)
        residual[:, t] = (positions[:, t]-shift)@r.T-reference
    return residual, np.array(rotations), np.array(offsets)


def boundary_fit(nodes, q, displacement, good, support, radius=56.):
    """Local affine boundary interpolation; never consults interior validation data."""
    ids = np.flatnonzero(support); tree = cKDTree(q[ids])
    neighbors = tree.query_ball_point(nodes, radius)
    result = np.empty((len(nodes), displacement.shape[1], 2)); neff = []; conditions = []
    for i, (node, nearby) in enumerate(zip(nodes, neighbors)):
        ix = ids[np.array(nearby, int)]
        if len(ix) < 8:
            raise ValueError("Insufficient boundary support")
        rel = (q[ix]-node)/radius; design = np.c_[np.ones(len(ix)), rel]
        spatial = np.exp(-np.sum(rel*rel, axis=1)/(.5**2*2))
        w = spatial[:, None]*good[ix]
        gram = np.einsum('nt,ni,nj->tij', w, design, design)
        rhs = np.einsum('nt,ni,ntd->tid', w, design, displacement[ix])
        eig = np.linalg.eigvalsh(gram); condition = eig[:, -1]/np.maximum(eig[:, 0], 1e-30)
        effective = w.sum(0)**2/np.maximum((w*w).sum(0), 1e-30)
        if effective.min() < 8 or condition.max() > 1000:
            raise ValueError(f"Unreliable boundary interpolation at {node}: neff={effective.min()}, cond={condition.max()}")
        result[i] = np.linalg.solve(gram, rhs)[:, 0]
        neff.extend(effective); conditions.extend(condition)
    return result, dict(minimum_effective_neighbors=float(np.min(neff)), maximum_condition=float(np.max(conditions)))

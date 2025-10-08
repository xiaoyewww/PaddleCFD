import numpy as np
import paddle
from paddle.autograd import grad
from paddle.nn import Linear as Lin
from paddle.nn import ReLU
from paddle.nn import Sequential as Seq
from paddle.nn import Softplus
from paddle_geometric.nn import MessagePassing


def make_packer(n, n_f):
    def pack(x):
        return x.reshape(-1, n_f * n)

    return pack


def make_unpacker(n, n_f):
    def unpack(x):
        return x.reshape(-1, n, n_f)

    return unpack


def get_edge_index(n, sim):
    if sim in ["string", "string_ball"]:
        # Should just be along it.
        top = paddle.arange(0, n - 1)
        bottom = paddle.arange(1, n)
        edge_index = paddle.concat((paddle.concat((top, bottom))[None], paddle.concat((bottom, top))[None]), dim=0)
    else:
        adj = (np.ones((n, n)) - np.eye(n)).astype(int)
        edge_index = paddle.to_tensor(np.array(np.where(adj)))

    return edge_index


class GN(MessagePassing):
    def __init__(self, n_f, msg_dim, ndim, hidden=300, aggr="add"):
        super(GN, self).__init__(aggr=aggr)  # "Add" aggregation.
        self.msg_fnc = Seq(
            Lin(2 * n_f, hidden),
            ReLU(),
            Lin(hidden, hidden),
            ReLU(),
            Lin(hidden, hidden),
            ReLU(),
            Lin(hidden, msg_dim),
        )

        self.node_fnc = Seq(
            Lin(msg_dim + n_f, hidden),
            ReLU(),
            Lin(hidden, hidden),
            ReLU(),
            Lin(hidden, hidden),
            ReLU(),
            #             Lin(hidden, hidden),
            #             ReLU(),
            Lin(hidden, ndim),
        )

    # [docs]
    def forward(self, x, edge_index):
        # x is [n, n_f]
        x = x
        return self.propagate(edge_index, size=(x.shape[0], x.shape[0]), x=x)

    def message(self, x_i, x_j):
        # x_i has shape [n_e, n_f]; x_j has shape [n_e, n_f]
        tmp = paddle.concat([x_i, x_j], dim=1)  # tmp has shape [E, 2 * in_channels]
        return self.msg_fnc(tmp)

    def update(self, aggr_out, x=None):
        # aggr_out has shape [n, msg_dim]

        tmp = paddle.concat([x, aggr_out], dim=1)
        return self.node_fnc(tmp)


class OGN(GN):
    def __init__(self, n_f, msg_dim, ndim, dt, edge_index, aggr="add", hidden=300, nt=1):

        super(OGN, self).__init__(n_f, msg_dim, ndim, hidden=hidden, aggr=aggr)
        self.dt = dt
        self.nt = nt
        self.edge_index = edge_index
        self.ndim = ndim

    def just_derivative(self, g, augment=False, augmentation=3):
        x = g.x
        ndim = self.ndim
        if augment:
            augmentation = paddle.randn(1, ndim) * augmentation
            augmentation = augmentation.repeat(len(x), 1)
            x = x.index_add(index=paddle.arange(ndim), axis=1, value=augmentation)

        edge_index = g.edge_index

        return self.propagate(edge_index, size=(x.shape[0], x.shape[0]), x=x)

    def loss(self, g, augment=True, square=False, augmentation=3, **kwargs):
        if square:
            return paddle.sum((g.y - self.just_derivative(g, augment=augment, augmentation=augmentation)) ** 2)
        else:
            return paddle.sum(paddle.abs(g.y - self.just_derivative(g, augment=augment)))


class varGN(MessagePassing):
    def __init__(self, n_f, msg_dim, ndim, hidden=300, aggr="add"):
        super(varGN, self).__init__(aggr=aggr)  # "Add" aggregation.
        self.msg_fnc = Seq(
            Lin(2 * n_f, hidden),
            ReLU(),
            Lin(hidden, hidden),
            ReLU(),
            Lin(hidden, hidden),
            ReLU(),
            Lin(hidden, msg_dim * 2),
        )

        self.node_fnc = Seq(
            Lin(msg_dim + n_f, hidden),
            ReLU(),
            Lin(hidden, hidden),
            ReLU(),
            Lin(hidden, hidden),
            ReLU(),
            Lin(hidden, ndim),
        )
        self.sample = True

    def forward(self, x, edge_index):
        x = x
        return self.propagate(edge_index, size=(x.shape[0], x.shape[0]), x=x)

    def message(self, x_i, x_j):
        # x_i has shape [n_e, n_f]; x_j has shape [n_e, n_f]
        tmp = paddle.concat([x_i, x_j], dim=1)  # tmp has shape [E, 2 * in_channels]
        raw_msg = self.msg_fnc(tmp)
        mu = raw_msg[:, 0::2]
        logvar = raw_msg[:, 1::2]
        actual_msg = mu
        if self.sample:
            actual_msg += paddle.randn(mu.shape) * paddle.exp(logvar / 2)

        return actual_msg

    def update(self, aggr_out, x=None):
        tmp = paddle.concat([x, aggr_out], dim=1)
        return self.node_fnc(tmp)


class varOGN(varGN):
    def __init__(self, n_f, msg_dim, ndim, dt, edge_index, aggr="add", hidden=300, nt=1):

        super(varOGN, self).__init__(n_f, msg_dim, ndim, hidden=hidden, aggr=aggr)
        self.dt = dt
        self.nt = nt
        self.edge_index = edge_index
        self.ndim = ndim

    def just_derivative(self, g, augment=False):
        x = g.x
        ndim = self.ndim
        if augment:
            augmentation = paddle.randn(1, ndim) * 3
            augmentation = augmentation.repeat(len(x), 1)
            x = x.index_add(index=paddle.arange(ndim), axis=1, value=augmentation)

        edge_index = g.edge_index

        return self.propagate(edge_index, size=(x.shape[0], x.shape[0]), x=x)

    def loss(self, g, augment=True, square=False, **kwargs):
        if square:
            return paddle.sum((g.y - self.just_derivative(g, augment=augment)) ** 2)
        else:
            return paddle.sum(paddle.abs(g.y - self.just_derivative(g, augment=augment)))


class HGN(MessagePassing):
    def __init__(self, n_f, ndim, hidden=300):
        super(HGN, self).__init__(aggr="add")  # "Add" aggregation.
        self.pair_energy = Seq(
            Lin(2 * n_f, hidden),
            Softplus(),
            Lin(hidden, hidden),
            Softplus(),
            Lin(hidden, hidden),
            Softplus(),
            Lin(hidden, 1),
        )

        self.self_energy = Seq(
            Lin(n_f, hidden),
            Softplus(),
            Lin(hidden, hidden),
            Softplus(),
            Lin(hidden, hidden),
            Softplus(),
            Lin(hidden, 1),
        )
        self.ndim = ndim

    def forward(self, x, edge_index):
        # x is [n, n_f]
        x = x
        return self.propagate(edge_index, size=(x.shape[0], x.shape[0]), x=x)

    def message(self, x_i, x_j):
        # x_i has shape [n_e, n_f]; x_j has shape [n_e, n_f]
        tmp = paddle.concat([x_i, x_j], dim=1)  # tmp has shape [E, 2 * in_channels]
        return self.pair_energy(tmp)

    def update(self, aggr_out, x=None):
        # aggr_out has shape [n, msg_dim]

        sum_pair_energies = aggr_out
        self_energies = self.self_energy(x)
        return sum_pair_energies + self_energies

    def just_derivative(self, g, augment=False, augmentation=3):
        # x is [n, n_f]f
        x = g.x
        ndim = self.ndim
        if augment:
            augmentation = paddle.randn(1, ndim) * augmentation
            augmentation = augmentation.repeat(len(x), 1)
            x = x.index_add(index=paddle.arange(ndim), axis=1, value=augmentation)

        # Make momenta:
        x = paddle.to_tensor(
            paddle.concat((x[:, :ndim], x[:, ndim : 2 * ndim] * x[:, [-1] * ndim], x[:, 2 * ndim :]), dim=1),
            stop_gradient=False,
        )

        edge_index = g.edge_index
        total_energy = self.propagate(edge_index, size=(x.shape[0], x.shape[0]), x=x).sum()

        dH = grad(total_energy, x, create_graph=True)[0]
        dH_dq = dH[:, :ndim]
        dH_dp = dH[:, ndim : 2 * ndim]

        dq_dt = dH_dp
        dp_dt = -dH_dq
        dv_dt = dp_dt / x[:, [-1] * ndim]
        return paddle.concat((dq_dt, dv_dt), dim=1)

    def loss(self, g, augment=True, square=False, reg=True, augmentation=3, **kwargs):
        all_derivatives = self.just_derivative(g, augment=augment, augmentation=augmentation)
        ndim = self.ndim
        dv_dt = all_derivatives[:, self.ndim :]

        if reg:
            ## If predicting dq_dt too, the following regularization is important:
            edge_index = g.edge_index
            x = g.x
            # make momenta:
            x = paddle.to_tensor(
                paddle.concat((x[:, :ndim], x[:, ndim : 2 * ndim] * x[:, [-1] * ndim], x[:, 2 * ndim :]), dim=1),
                stop_gradient=False,
            )
            # self_energies = self.self_energy(x)
            total_energy = self.propagate(edge_index, size=(x.shape[0], x.shape[0]), x=x)
            # pair_energies = total_energy - self_energies
            # regularization = 1e-3 * torch.sum((pair_energies)**2)
            dH = grad(total_energy.sum(), x, create_graph=True)[0]
            dH_dother = dH[2 * ndim :]
            # Punish total energy and gradient with respect to other variables:
            regularization = 1e-6 * (paddle.sum((total_energy) ** 2) + paddle.sum((dH_dother) ** 2))
            return paddle.sum(paddle.abs(g.y - dv_dt)) + regularization
        else:
            return paddle.sum(paddle.abs(g.y - dv_dt))

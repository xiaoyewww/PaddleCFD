import numpy as np
import numpy as onp
import paddle
import pandas as pd
from paddle.optimizer.lr import OneCycleLR
from paddle_geometric.data import Data
from paddle_geometric.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from ppcfd.models.ppgraphnet.models import OGN
from ppcfd.models.ppgraphnet.models import get_edge_index
from ppcfd.models.ppgraphnet.models import varOGN
from ppcfd.models.ppgraphnet.simulate import SimulationDataset


# from paddle.autograd import Variable


# paddle.set_device("gpu")
paddle.set_device("cpu")

# Number of simulations to run (it's fast, don't worry):
ns = 10000
# Potential (see below for options)
sim = "spring"
# Number of nodes
n = 4
# Dimension
dim = 2
# Number of time steps
nt = 1000


# Standard simulation sets:
n_set = [4, 8]
sim_sets = [
    {"sim": "r1", "dt": [5e-3], "nt": [1000], "n": n_set, "dim": [2, 3]},
    {"sim": "r2", "dt": [1e-3], "nt": [1000], "n": n_set, "dim": [2, 3]},
    {"sim": "spring", "dt": [1e-2], "nt": [1000], "n": n_set, "dim": [2, 3]},
    {"sim": "string", "dt": [1e-2], "nt": [1000], "n": [30], "dim": [2]},
    {"sim": "charge", "dt": [1e-3], "nt": [1000], "n": n_set, "dim": [2, 3]},
    {"sim": "superposition", "dt": [1e-3], "nt": [1000], "n": n_set, "dim": [2, 3]},
    {"sim": "damped", "dt": [2e-2], "nt": [1000], "n": n_set, "dim": [2, 3]},
    {"sim": "discontinuous", "dt": [1e-2], "nt": [1000], "n": n_set, "dim": [2, 3]},
]


# Select the hand-tuned dt value for a smooth simulation
# (since scales are different in each potential):
dt = [ss["dt"][0] for ss in sim_sets if ss["sim"] == sim][0]

title = "{}_n={}_dim={}_nt={}_dt={}".format(sim, n, dim, nt, dt)
print("Running on", title)


s = SimulationDataset(sim, n=n, dim=dim, nt=nt // 2, dt=dt)
# Update this to your own dataset, or regenerate:
base_str = "./"
data_str = title
s.simulate(ns)

data = s.data
print(s.data.shape)

s.plot(0, animate=True, plot_size=False)

accel_data = s.get_acceleration()
X = paddle.to_tensor(np.concatenate([s.data[:, i] for i in range(0, s.data.shape[1], 5)]))
y = paddle.to_tensor(np.concatenate([accel_data[:, i] for i in range(0, s.data.shape[1], 5)]))


X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False)


aggr = "add"
hidden = 300

test = "_l1_"

msg_dim = 100
n_f = data.shape[3]


edge_index = get_edge_index(n, sim)

if test == "_kl_":
    ogn = varOGN(n_f, msg_dim, dim, dt=0.1, hidden=hidden, edge_index=get_edge_index(n, sim), aggr=aggr)
else:
    ogn = OGN(n_f, msg_dim, dim, dt=0.1, hidden=hidden, edge_index=get_edge_index(n, sim), aggr=aggr)

messages_over_time = []
ogn = ogn

_q = Data(x=X_train[0], edge_index=edge_index, y=y_train[0])
print(
    ogn(_q.x, _q.edge_index),
    ogn.just_derivative(_q).shape,
    _q.y.shape,
    ogn.loss(_q),
)

batch = int(64 * (4 / n) ** 2)
trainloader = DataLoader(
    [
        Data(
            paddle.to_tensor(X_train[i], stop_gradient=False),
            edge_index=edge_index,
            y=paddle.to_tensor(y_train[i], stop_gradient=False),
        )
        for i in range(len(y_train))
    ],
    batch_size=batch,
    shuffle=True,
)

testloader = DataLoader(
    [Data(X_test[i], edge_index=edge_index, y=y_test[i]) for i in range(len(y_test))], batch_size=1024, shuffle=True
)


def new_loss(self, g, augment=True, square=False):
    if square:
        return paddle.sum((g.y - self.just_derivative(g, augment=augment)) ** 2)
    else:
        base_loss = paddle.sum(paddle.abs(g.y - self.just_derivative(g, augment=augment)))
        if test in ["_l1_", "_kl_"]:
            s1 = g.x[self.edge_index[0]]
            s2 = g.x[self.edge_index[1]]
            if test == "_l1_":
                m12 = self.message(s1, s2)
                regularization = 1e-2
                # Want one loss value per row of g.y:
                normalized_l05 = paddle.sum(paddle.abs(m12))
                return base_loss, regularization * batch * normalized_l05 / n**2 * n
            elif test == "_kl_":
                regularization = 1
                # Want one loss value per row of g.y:
                tmp = paddle.concat([s1, s2], dim=1)  # tmp has shape [E, 2 * in_channels]
                raw_msg = self.msg_fnc(tmp)
                mu = raw_msg[:, 0::2]
                logvar = raw_msg[:, 1::2]
                full_kl = paddle.sum(paddle.exp(logvar) + mu**2 - logvar) / 2.0
                return base_loss, regularization * batch * full_kl / n**2 * n
        return base_loss


init_lr = 1e-3

opt = paddle.optimizer.Adam(parameters=ogn.parameters(), learning_rate=init_lr, weight_decay=1e-8)

# total_epochs = 200
total_epochs = 30


batch_per_epoch = int(1000 * 10 / (batch / 32.0))

sched = OneCycleLR(
    max_learning_rate=init_lr,
    total_steps=batch_per_epoch * total_epochs,  # len(trainloader),
    end_learning_rate=init_lr / (25.0 * 1e5),
)
opt.set_lr_scheduler(scheduler=sched)

batch_per_epoch

epoch = 0


onp.random.seed(0)
test_idxes = onp.random.randint(0, len(X_test), 1000)

# Record messages over test dataset here:
newtestloader = DataLoader(
    [Data(X_test[i], edge_index=edge_index, y=y_test[i]) for i in test_idxes], batch_size=len(X_test), shuffle=False
)


def get_messages(ogn):

    def get_message_info(tmp):
        ogn.cpu()

        s1 = tmp.x[tmp.edge_index[0]]
        s2 = tmp.x[tmp.edge_index[1]]
        tmp = paddle.concat([s1, s2], dim=1)  # tmp has shape [E, 2 * in_channels]
        if test == "_kl_":
            raw_msg = ogn.msg_fnc(tmp)
            mu = raw_msg[:, 0::2]

            m12 = mu
        else:
            m12 = ogn.msg_fnc(tmp)

        all_messages = paddle.concat((s1, s2, m12), dim=1)
        if dim == 2:
            columns = [elem % (k) for k in range(1, 3) for elem in "x%d y%d vx%d vy%d q%d m%d".split(" ")]
            columns += ["e%d" % (k,) for k in range(msg_dim)]
        elif dim == 3:
            columns = [elem % (k) for k in range(1, 3) for elem in "x%d y%d z%d vx%d vy%d vz%d q%d m%d".split(" ")]
            columns += ["e%d" % (k,) for k in range(msg_dim)]

        return pd.DataFrame(data=all_messages.cpu().detach().numpy(), columns=columns)

    msg_info = []
    for i, g in enumerate(newtestloader):
        msg_info.append(get_message_info(g))

    msg_info = pd.concat(msg_info)
    msg_info["dx"] = msg_info.x1 - msg_info.x2
    msg_info["dy"] = msg_info.y1 - msg_info.y2
    if dim == 2:
        msg_info["r"] = np.sqrt((msg_info.dx) ** 2 + (msg_info.dy) ** 2)
    elif dim == 3:
        msg_info["dz"] = msg_info.z1 - msg_info.z2
        msg_info["r"] = np.sqrt((msg_info.dx) ** 2 + (msg_info.dy) ** 2 + (msg_info.dz) ** 2)

    return msg_info


recorded_models = []

for epoch in tqdm(range(epoch, total_epochs)):
    total_loss = 0.0
    i = 0
    num_items = 0
    while i < batch_per_epoch:
        # [TODO] cannot read data from dataloader, the error is in dataloader_iter.py(self._reader.read_next_list()[0]), which is incompatible with Data class
        for ginput in trainloader:
            if i >= batch_per_epoch:
                break
            opt.clear_gradients(False)
            ginput.x = ginput.x
            ginput.y = ginput.y
            ginput.edge_index = ginput.edge_index
            ginput.batch = ginput.batch
            if test in ["_l1_", "_kl_"]:
                loss, reg = new_loss(ogn, ginput, square=False)
                ((loss + reg) / int(ginput.batch[-1] + 1)).backward()
            else:
                loss = ogn.loss(ginput, square=False)
                (loss / int(ginput.batch[-1] + 1)).backward()
            opt.step()
            sched.step()

            total_loss += loss.item()
            i += 1
            num_items += int(ginput.batch[-1] + 1)

    cur_loss = total_loss / num_items
    print(cur_loss)
    cur_msgs = get_messages(ogn)
    cur_msgs["epoch"] = epoch
    cur_msgs["loss"] = cur_loss
    messages_over_time.append(cur_msgs)

    ogn.cpu()

    recorded_models.append(ogn.state_dict())

# import pickle as pkl
# pkl.dump(messages_over_time,
#     open('messages_over_time.pkl', 'wb'))
# messages_over_time = pkl.load(open('messages_over_time.pkl', 'rb'))

# pkl.dump(recorded_models,
#     open('models_over_time.pkl', 'wb'))

# recorded_models = pkl.load(open('models_over_time.pkl', 'rb'))

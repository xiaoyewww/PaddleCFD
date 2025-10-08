# Symbolic Deep Learning

## 1. Background

## 2. Problem Definition

## 3. Model Design

## 4. Dataset

The point set $\Xi$ used by MultiONet forms a regular $29 \times 29$ grid over domain $\Omega$. The input permeability fields sampled at these grid points yield the training dataset ${\hat{a}^{(i)}}_{i=1}^N$.

To evaluate MultiONet's performance, two test sets are used:

* **In-distribution test set**: 200 samples drawn from the same distribution as training data.
* **Out-of-distribution test set**: 200 samples drawn from a zero-truncated Gaussian process $GP(0, (-\Delta + 16I)^{-2})$. While the value range is similar, higher-order correlation functions differ.

For each sample, the PDE ground truth solution $u$ is computed using the Finite Element Method (FEM) on a $29 \times 29$ grid.

## 5. Model Training & Evaluation

* Install dependencies:

```sh
pip install -r requirements.txt
pip install git+https://github.com/BeingGod/paddle_geometric.git

# install jax as following https://github.com/jax-ml/jax?tab=readme-ov-file#instructions
pip install -U "jax[cuda12]"
```

* Generate simulation data:

```sh
wget -nc -P ./Problems/DarcyFlow_2d/ https://paddle-org.bj.bcebos.com/paddlecfd/datasets/ppdeeponet/darcyflow/smh_train.mat
wget -nc -P ./Problems/DarcyFlow_2d/ https://paddle-org.bj.bcebos.com/paddlecfd/datasets/ppdeeponet/darcyflow/smh_test_in.mat
```

* Train the model:

```sh
python pimultionet.py
```

* Evaluate the model:

```sh
wget -nc -P ./saved_models/PIMultiONetBatch_fdm_TS/ https://paddle-org.bj.bcebos.com/paddlecfd/checkpoints/ppdeeponet/darcyflow/loss_pimultionet.mat
wget -nc -P ./saved_models/PIMultiONetBatch_fdm_TS/ https://paddle-org.bj.bcebos.com/paddlecfd/checkpoints/ppdeeponet/darcyflow/model_enc.pdparams
wget -nc -P ./saved_models/PIMultiONetBatch_fdm_TS/ https://paddle-org.bj.bcebos.com/paddlecfd/checkpoints/ppdeeponet/darcyflow/model_u.pdparams

python pimultionet.py --mode eval
```

## 6. Model Results

The following figure compares the pressure field predicted by PI-MultiONet and the ground truth FEM solution on the test set. As shown, PI-MultiONet performs well and accurately predicts the pressure distribution.

![result](./image/result.png)

Optimizing with the second-order optimizer **SOAP** can improve model performance. Compared to **AdamW**, SOAP achieves better performance in fewer iterations. The L2 errors of models trained with SOAP and AdamW are **0.0054** and **0.0060**, respectively, representing a **10% improvement in accuracy**.

## 7. Reference Links

* [https://github.com/yaohua32/Deep-Neural-Operators-for-PDEs](https://github.com/yaohua32/Deep-Neural-Operators-for-PDEs)
* [https://github.com/PredictiveIntelligenceLab/jaxpi/tree/pirate](https://github.com/PredictiveIntelligenceLab/jaxpi/tree/pirate)
* [DGenNO: a novel physics-aware neural operator for solving forward and inverse PDE problems based on deep, generative probabilistic modeling](https://doi.org/10.1016/j.jcp.2025.114137)
* [Soap: Improving and stabilizing shampoo using adam](https://arxiv.org/abs/2409.11321)
* [Gradient Alignment in Physics-informed Neural Networks: A Second-Order Optimization Perspective](https://arxiv.org/abs/2502.00604)

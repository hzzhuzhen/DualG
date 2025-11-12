Thanks for your attention to our AAAI 2026 paper.

 To run our code, please excute the following shell code to run PLAIN. 

```
nohup python -u main_gpu.py --using_lp > demo.log 2>&1 &
python main_dualg.py --ds MNIST_MIPL --ds_suffix 1 --lr 0.01 --epochs 100 --normalize false --isMixLoss true --w_entropy_A 0.001 --lambda_recon_rate 0.84 --mu 1.0 > demo.log 2>&1 &

```

------

This code package can be used freely for academic, non-profit purposes. The related paper is as follows,

```
```

## Requirements

```sh
numpy==1.21.5
scikit_learn==1.3.1
scipy==1.7.3
torch==1.12.1+cu113
```

To install the requirement packages, please run the following command:

```sh
pip install -r requirements.txt
```

## Datasets

The datasets used in this paper can be found on this [link](http://palm.seu.edu.cn/zhangml/Resources.htm#MIPL_data).


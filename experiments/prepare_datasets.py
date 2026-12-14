"""Download and prepare the seven datasets used in the 49-page draft."""
from experiments.download_datasets import ROOT,fetch,main as download_other_data
from experiments.classification_data import prepare
from gaussian_snn.datasets import prepare_dataset

MNIST={
 'train-images-idx3-ubyte.gz':'f68b3c2dcbeaaa9fbdd348bbdeb94873',
 'train-labels-idx1-ubyte.gz':'d53e105ee54ea40749a09fcbcd1e9432',
 't10k-images-idx3-ubyte.gz':'9fb629c4189551a2d022fa330f9573f3',
 't10k-labels-idx1-ubyte.gz':'ec29112dd5afa0611ce80d1b7f02629c',
}

def main():
 # Public mirror and checksums from torchvision's MNIST resource definition:
 # https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py
 for name,md5 in MNIST.items():fetch('https://ossci-datasets.s3.amazonaws.com/mnist/'+name,ROOT/'data/torchvision/MNIST/raw'/name,md5)
 download_other_data()
 for name in ['mnist','fashion_mnist','optdigits','kmnist','cifar10']:prepare(name)
 for name in ['concrete','energy']:prepare_dataset(name)

if __name__=='__main__':main()

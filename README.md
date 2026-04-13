<div align="center">
<h1>
Leveraging Image Matching Toward End-to-End Relative Camera Pose Regression <br>
<sub><sup>
GCPR 2024 (Oral)
</sup></sub>
</h1>

<p>
<a href="https://arxiv.org/abs/2211.14950">Paper</a> |
<a href="https://fadikhatib.github.io/GRelPose">Project Page</a>
</p>

<!-- (<a href="https://sites.google.com/view/calipose2025/home" target="_blank">CALIPOSE</a>) -->

<p><b><a href="https://www.weizmann.ac.il/pages/">Weizmann Institute of Science</a></b></p>

<p>
<a href="https://fadikhatib.github.io/">Fadi Khatib*</a>,
<a href="https://scholar.google.com/citations?user=x-L1hsAAAAAJ&hl=en">Yuval Margalit*</a>,
<a href="https://www.weizmann.ac.il/math/meirav/">Meirav Galun</a>,
<a href="https://www.weizmann.ac.il/math/ronen/home">Ronen Basri</a>
</p>
</div>

<pre><code class="language-bibtex">
@inproceedings{khatib2024leveraging,
  title={Leveraging Image Matching Toward End-to-End Relative Camera Pose Regression},
  author={Khatib, Fadi and Margalit, Yuval and Galun, Meirav and Basri, Ronen},
  booktitle={DAGM German Conference on Pattern Recognition},
  pages={185--201},
  year={2024},
  organization={Springer}
}
</code></pre>

<h2>Overview</h2>

<p>
We propose to leverage Image Matching (IM) as a pre-trained task for relative pose regression. Specifically, we use LoFTR, an architecture that utilizes an attention-based network pre-trained on ScanNet, to extract semi-dense feature maps, which are then warped and fed into a pose regression network.
</p>

<h2>Quick Start</h2>
<p>
This repository was tested with <b>Python 3.8</b> and <b>CUDA 11.3.1</b>.
</p>

<h2>Setup</h2>
<p>
First, clone this repository to your local machine and set up the Conda environment with all required dependencies:
</p>

<pre><code>
git clone https://github.com/FadiKhatib/grelpose_.git  
cd grelpose_
conda env create -f environment.yaml
conda activate grelpose
</code></pre>

<h3>Folders</h3>
<p>The repository should contain the following folders:</p>

<pre><code>
grelpose_
├── src
├── data
│   ├── 7scenes
│   ├── scannet
│   ├── CambridgeLandmarks
│   └── pairs_data
├── configs
├── environment.yml
├── results
├── weights
</code></pre>

<h3>Data and Pretrained Model</h3>

<p>
For downloading the datasets, please refer to 
<a href="./data.md">this page</a>.
<br><br>
The pretrained models can be downloaded from 
<a href="https://www.dropbox.com/scl/fi/zlq5urf252j6lwm1ipt7r/pretrained_models_grelpose.zip?rlkey=kcc2zhmej498fbwy577nq2hqo&st=o368g85z&dl=0" target="_blank">
this link
</a>.
They should be placed in the <code>weights/</code> directory.
</p>

<h2>How to use</h2>

<h3>Training</h3>

<p>To train <b>GRelPose</b> on the <b>ScanNet</b> dataset:</p>
<pre><code>
python train.py --data_cfg_path configs/data/scannet_trainval.py --main_cfg_path configs/loftr/indoor/loftr_ds_dense.py --gpus 4 --batch_size 50 --num_workers 8 --max_epochs 60
</code></pre>

<p>To train <b>GRelPose</b> on the <b>7-Scenes</b> dataset:</p>
<pre><code>
python train.py --data_cfg_path configs/data/7scenes_config.py --main_cfg_path configs/loftr/indoor/loftr_ds_dense.py --gpus 4 --batch_size 50 --num_workers 8 --max_epochs 80
</code></pre>

<p>To train <b>GRelPose</b> on <b>6 out of the 7 scenes</b> of <b>7-Scenes</b> (leave-one-scene-out setting; to change the excluded scene, update the <code>--excluded_scene_index</code> argument):</p>
<pre><code>
python train.py --data_cfg_path configs/data/7scenes_config.py --main_cfg_path configs/loftr/indoor/loftr_ds_dense.py --gpus 4 --batch_size 50 --num_workers 8 --max_epochs 80 --excluded_scene_index 1
</code></pre>

<hr>

<h3>Evaluation</h3>

<p>To evaluate <b>GRelPose</b> on the <b>7-Scenes</b> test splits (one split per scene):</p>
<pre><code>
python test.py --data_cfg_path=configs/data/7scenes_config.py --main_cfg_path=configs/loftr/indoor/loftr_ds_dense.py --ckpt_path=weights/7scenes_pretrained.ckpt --test_scene_index 0
</code></pre>

<p>To evaluate <b>GRelPose</b> on the <b>Cambridge Landmarks</b> scenes:</p>
<pre><code>
python test.py --data_cfg_path=configs/data/cambridge_config.py --main_cfg_path=configs/loftr/indoor/loftr_ds_dense.py --ckpt_path=weights/scannet_pretrained.ckpt --test_scene_index 0
</code></pre>

<p>To evaluate <b>GRelPose</b> on the <b>ScanNet</b> test split:</p>
<pre><code>
python test.py --data_cfg_path=configs/data/scannet_test_1500.py --main_cfg_path=configs/loftr/indoor/loftr_ds_dense.py --ckpt_path=weights/scannet_pretrained.ckpt
</code></pre>

<h2>Acknowledgements</h2>

<p>
Thanks to these great repositories: 
<a href="https://github.com/zju3dv/LoFTR">LoFTR</a>, 
<a href="https://github.com/kornia/kornia">Kornia</a>, 
<a href="https://github.com/nianticlabs/map-free-reloc">Map-Free-Reloc</a>.
</p>

<h2>License</h2>

<p>
See the <a href="./LICENSE">LICENSE</a> file for details about the license under which this code is made available.
</p>

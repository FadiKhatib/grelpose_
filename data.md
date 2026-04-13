<h2>Data</h2>

<p>
This repository supports training and evaluation on the following datasets:
</p>

<ul>
  <li><b>ScanNet</b></li>
  <li><b>7-Scenes</b></li>
  <li><b>Cambridge Landmarks</b></li>
</ul>

<hr>

<h3>Dataset Preparation</h3>

<p>
Download the precomputed pairs data from 
<a href="https://www.dropbox.com/scl/fi/lwl3j05swzbvdplnssegc/pairs_data.zip?rlkey=wjlsle4pbovq42kd2xsy6suom&st=qmgiv58b&dl=0" target="_blank">
this link
</a>,
extract the zip file, and place it under <code>data/pairs_data</code>.
</p>

<h4>ScanNet</h4>
<ul>
  <li>
    Download the ScanNet dataset following the 
    <a href="https://github.com/ScanNet/ScanNet#scannet-data" target="_blank">official instructions</a>.
  </li>
  <li>Extract the dataset root folder to <code>data/scannet</code>.</li>
  <li>
    Download the 
    <a href="https://storage.googleapis.com/niantic-lon-static/research/map-free-reloc/assets/scannet_indices.zip" target="_blank">
    ScanNet indices
    </a> used for train/val/test splits.
  </li>
  <li>Extract the zip file contents to <code>data/scannet/index</code>.</li>
</ul>

<p>Expected directory structure:</p>
<pre><code>
data/scannet/
├── train/
├── test/
└── index/
</code></pre>

<h4>7-Scenes</h4>
<ul>
  <li>
    Download the 
    <a href="https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/" target="_blank">
    7-Scenes dataset
    </a>.
  </li>
  <li>Extract all files to <code>data/7scenes</code>.</li>
</ul>

<p>Expected directory structure:</p>
<pre><code>
data/7scenes/
├── chess/
├── fire/
├── heads/
├── office/
├── pumpkin/
├── redkitchen/
└── stairs/
</code></pre>

<h4>Cambridge Landmarks</h4>

<p>
Cambridge Landmarks is used for outdoor evaluation.
</p>

<p>
Download the scenes:
<a href="https://www.repository.cam.ac.uk/handle/1810/251291" target="_blank">Great Court</a>,
<a href="https://www.repository.cam.ac.uk/handle/1810/251342" target="_blank">Kings College</a>,
<a href="https://www.repository.cam.ac.uk/handle/1810/251340" target="_blank">Old Hospital</a>,
<a href="https://www.repository.cam.ac.uk/handle/1810/251336" target="_blank">Shop Facade</a>,
<a href="https://www.repository.cam.ac.uk/handle/1810/251294" target="_blank">St. Marys Church</a>.
</p>

<p>
Place them under <code>data/CambridgeLandmarks</code>.
</p>

<p>Expected directory structure:</p>

<pre><code>
data/CambridgeLandmarks/
├── KingsCollege/
├── OldHospital/
├── ShopFacade/
└── StMarysChurch/
</code></pre>

<hr>

<p>
Once the datasets are downloaded and placed correctly, no additional preprocessing is required.
All dataset parsing and pair loading are handled automatically by the code.
</p>
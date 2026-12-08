$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$python = (Resolve-Path '.venv/Scripts/python.exe').Path
$env:HF_HOME = Join-Path $PSScriptRoot '.hf'
$env:TORCH_HOME = Join-Path $PSScriptRoot '.torch'
$env:HF_HUB_DISABLE_XET = '1'
$env:HF_HUB_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
$env:PYTHONUTF8 = '1'
$env:MPLBACKEND = 'Agg'

function Invoke-ProjectPython {
    & $python -u @args
    if ($LASTEXITCODE -ne 0) {
        throw "Python exited with code $LASTEXITCODE while running $args"
    }
}

if (@(Get-ChildItem data/fake/sd15 -File -Filter *.png).Count -lt 500) {
    throw 'The initial SD 1.5 job must produce 500 images before continuing.'
}
Invoke-ProjectPython -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
if (@(Get-ChildItem data/fake/sd21 -File -Filter *.png -ErrorAction SilentlyContinue).Count -lt 500) {
    Invoke-ProjectPython scripts/generate_images.py --gen sd21 --n 500 --batch 3
}
if (@(Get-ChildItem data/fake/sdxl_turbo -File -Filter *.png -ErrorAction SilentlyContinue).Count -lt 500) {
    Invoke-ProjectPython scripts/generate_images.py --gen sdxl_turbo --n 500 --batch 4
}

Invoke-ProjectPython -c 'from pathlib import Path; import random, zipfile; from huggingface_hub import hf_hub_download; archive=hf_hub_download(''sywang/CNNDetection'',''progan_testset.zip'',repo_type=''dataset''); output=Path(''data/fake/progan''); output.mkdir(parents=True,exist_ok=True); z=zipfile.ZipFile(archive); files=sorted(n for n in z.namelist() if ''1_fake'' in Path(n).parts and Path(n).suffix.lower() in {''.jpg'',''.jpeg'',''.png'',''.webp''}); selected=random.Random(0).sample(files,500); [(output/f''{i:04d}{Path(n).suffix}'').write_bytes(z.read(n)) for i,n in enumerate(selected)]; print(''Extracted 500 ProGAN samples'')'

foreach ($generator in @('sd15', 'sd21', 'sdxl_turbo', 'progan')) {
    $count = @(Get-ChildItem "data/fake/$generator" -File).Count
    if ($count -ne 500) { throw "$generator has $count images. Expected 500." }
}
if (@(Get-ChildItem data/real -File -Filter *.jpg).Count -lt 500) {
    throw 'There are fewer than 500 COCO images ready.'
}
Invoke-ProjectPython scripts/build_manifest.py --data data --max_per_gen 500

function Invoke-Experiment($protocol, $model, $name, $batchSize, $options, $overrides) {
    Write-Host "Training $name with $model and protocol $protocol"
    Invoke-ProjectPython -c 'from aidetect.train import get_device; from aidetect.run import main; device=get_device(); assert device.type==''cuda'',device; print(''Training device:'',device); main()' --protocol $protocol --model $model --name $name @options --set num_workers=0 batch_size=$batchSize @overrides
    Invoke-ProjectPython -m aidetect.report --name $name --model $model
}

Invoke-Experiment all resnet50 baseline-all 32 @() @()
Invoke-Experiment single resnet50 baseline-single 32 @('--robustness') @()
Invoke-Experiment logo resnet50 baseline-logo 32 @('--robustness','--gradcam') @()
Invoke-Experiment logo clip_linear baseline-logo 32 @('--robustness') @()
Invoke-Experiment logo vit_b16 baseline-logo 16 @('--robustness') @()
Invoke-Experiment logo resnet50 aug 32 @('--robustness') @('train_augment.blur_p=0.3','train_augment.jpeg_p=0.3','train_augment.resize_p=0.3')
Invoke-Experiment logo resnet50_freq freq 32 @('--robustness') @()
Invoke-Experiment logo resnet50 baseline-logo-jpeg 32 @('--robustness') @('force_jpeg_quality=95')
Write-Host 'README GPU experiments completed.'

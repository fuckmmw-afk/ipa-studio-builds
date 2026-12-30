Как получена `Models/ZoomUNet.mlpackage`: `collapse.py` сворачивает целочисленную эмуляцию VivoGAN в 28 обычных свёрток, `layers.py` нормирует веса, `emit.py` пишет FP16 Core ML (работает и на Linux). Каждый скрипт принимает рабочую папку, где лежит `m/VivoGAN/{model.mlmodel,weights/weight.bin}` и `pb/coremltools/proto`. Среднее расхождение с исходной моделью около 0,1 из 255.

## sd/

Diffusion stage (`Models/Detail0..5.mlpackage`). `mil.py` and `sd.py` run the original integer-emulation graphs from
`SDTests/` exactly, `stats.py` records value ranges on one photo tile, `fold.py` folds the graphs into an ordinary
float network, `irrun.py` checks it against the exact run with FP16 rounding, `emitsd.py` writes the Core ML parts.
`dref.py` writes `Tests/detail.rgb`. Only the HighRatio variant is used.

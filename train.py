import warnings, os
# os.environ["CUDA_VISIBLE_DEVICES"]="-1"    # 代表用cpu训练 不推荐！没意义！ 而且有些模块不能在cpu上跑
# os.environ["CUDA_VISIBLE_DEVICES"]="0"     # 代表用第一张卡进行训练  0：第一张卡 1：第二张卡
# 多卡训练参考<YOLOV11配置文件.md>下方常见错误和解决方案
warnings.filterwarnings('ignore')
from ultralytics import YOLO

# BILIBILI UP 魔傀面具
# 训练参数官方详解链接：https://docs.ultralytics.com/modes/train/#resuming-interrupted-trainings:~:text=a%20training%20run.-,Train%20Settings,-The%20training%20settings

# 训练过程中loss出现nan，可以尝试关闭AMP，就是把下方amp=False的注释去掉。
# 训练时候输出的AMP Check使用的YOLO11n的权重不是代表载入了预训练权重的意思，只是用于测试AMP，正常的不需要理会。

# 使用项目前必看<项目视频百度云链接.txt>的第一行有一个必看的视频!!
# 使用项目前必看<项目视频百度云链接.txt>的第一行有一个必看的视频!!
# 使用项目前必看<项目视频百度云链接.txt>的第一行有一个必看的视频!!
# 使用项目前必看<项目视频百度云链接.txt>的第一行有一个必看的视频!!

if __name__ == '__main__':
    #model = YOLO('ultralytics/cfg/models/11/yolo11-simon.yaml')
	#model = YOLO('ultralytics/cfg/models/11/yolo11-simonxxx.yaml')
    #model = YOLO('ultralytics/cfg/models/11/yolo11.yaml')

    #model = YOLO('ultralytics/cfg/models/11/yolo11-C3k2-DynamicConv.yaml')


    #model = YOLO('ultralytics/cfg/models/11/yolo11-C3k2-LFE.yaml')
    #model = YOLO('ultralytics/cfg/models/11/yolo11-C3k2-IDWC.yaml')
    #model = YOLO('ultralytics/cfg/models/11/yolo11-swintransformer.yaml')
    #model = YOLO('ultralytics/cfg/models/11/yolo11.yaml')
    #model = YOLO('ultralytics/cfg/models/11/yolo11-C3k2-CaFormer-CGLU.yaml')
    #model = YOLO('ultralytics/cfg/models/11/yolo11-C3k2-DBB.yaml')

    #model = YOLO('ultralytics/cfg/models/11/yolo11-C3k2-PConv.yaml')
    model = YOLO('ultralytics/cfg/models/11/yolo11-C3k2-OREPA.yaml')
    #model = YOLO('ultralytics/cfg/models/11/yolo11-LSCD.yaml')

    #model = YOLO('ultralytics/cfg/models/11/yolo11-C3k2-DRB.yaml')  #82
    #model = YOLO('ultralytics/cfg/models/11/yolo11-WaveletPool.yaml')  #83
    #model = YOLO('ultralytics/cfg/models/11/yolo11-DGCST.yaml')   #97
    #model = YOLO('ultralytics/cfg/models/11/yolo11-RGCSPELAN.yaml') #100
  
    #model.load('yolo11n.pt') # loading pretrain weights
    #model.train(data='/root/dataset/dataset_visdrone/data.yaml',
    #model.train(data='dataset/data19_workpiece.yaml',
    #model.train(data='dataset/voc2012_20_data.yaml',
    #model.train(data='dataset/voc2007_20_data.yaml',

    #model.train(data='dataset/data5_bearing_defect.yaml',
    #odel.train(data='dataset/data8_pcb.yaml',
    #model.train(data='dataset/safe4_data.yaml',
    ####################################################################################################################
    #model.train(data='dataset/data4_MRI_of_brain_tumors.yaml',
    #model.train(data='dataset/data5_tongue_diagnosis.yaml',
    #model.train(data='dataset/data21_tongue_diagnosis.yaml',
    #model.train(data='dataset/data5_pneumonia.yaml',
    #model.train(data='dataset/data2_gastric_cancer.yaml',
    #model.train(data='dataset/data2_intestinal_polyp.yaml',
    ####################################################################################################################
    #model.train(data='dataset/data5_seabed_animals.yaml',
    #model.train(data='dataset/data11_defect.yaml',
    #model.train(data='dataset/data13_fish.yaml',
    #model.train(data='dataset/data5_bearing_defect.yaml',

    model.train(data='dataset/data6_traffic_sign.yaml',
                cache=False,
                imgsz=640,
                epochs=500,
                #epochs=2,
                batch=64,
                #batch=16,
                close_mosaic=0,
                workers=4, # Windows下出现莫名其妙卡主的情况可以尝试把workers设置为0
                # device='0,1', # 指定显卡和多卡训练参考<YOLOV11配置文件.md>下方常见错误和解决方案
		        device='0',
                optimizer='SGD', # using SGD
                # patience=0, # set 0 to close earlystop.
                # resume=True, # 断点续训,YOLO初始化时选择last.pt
                # amp=False, # close amp | loss出现nan可以关闭amp
                # fraction=0.2,
                project='runs/train',
                name='exp',
                )

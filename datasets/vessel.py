
import logging
logger = logging.getLogger(__name__)

# encoding: utf-8
"""
@author:  sherlock
@contact: sherlockliao01@gmail.com
"""

import glob
import re

import os.path as osp

from .bases import BaseImageDataset
from collections import defaultdict
import pickle
class Vessel(BaseImageDataset):
    """
    Market1501
    Reference:
    Zheng et al. Scalable Person Re-identification: A Benchmark. ICCV 2015.
    URL: http://www.liangzheng.org/Project/project_reid.html

    Dataset statistics:
    # identities: 1501 (+1 for background)
    # images: 12936 (train) + 3368 (query) + 15913 (gallery)
    """
    dataset_dir = ''

    def __init__(self, root='', verbose=True, pid_begin = 0, **kwargs):
        super(Vessel, self).__init__()
        self.dataset_dir = osp.join(root, self.dataset_dir)
        self.train_dir = osp.join(self.dataset_dir, 'train')
        self.query_dir = osp.join(self.dataset_dir, 'query')
        self.gallery_dir = osp.join(self.dataset_dir, 'gallery')

        self._check_before_run()
        self.pid_begin = pid_begin
        train = self._process_dir(self.train_dir, relabel=True)
        query = self._process_dir(self.query_dir, relabel=False)
        gallery = self._process_dir(self.gallery_dir, relabel=False)

        if verbose:
            logger.info("=> Market1501 loaded")
            self.print_dataset_statistics(train, query, gallery)

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = self.get_imagedata_info(self.train)
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)

    def _check_before_run(self):
        """Check if all files are available before going deeper"""
        if not osp.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        if not osp.exists(self.train_dir):
            raise RuntimeError("'{}' is not available".format(self.train_dir))
        if not osp.exists(self.query_dir):
            raise RuntimeError("'{}' is not available".format(self.query_dir))
        if not osp.exists(self.gallery_dir):
            raise RuntimeError("'{}' is not available".format(self.gallery_dir))

    def _process_dir(self, dir_path, relabel=False):
        img_paths = glob.glob(osp.join(dir_path, '*.jpg'))
        

        logger.debug(f"文件夹中找到的 .jpg 文件总数: {len(img_paths)}")
        

        pattern = re.compile(r'([-\d]+)_c(\d)s\d') 

        pid_container = set()
        dataset = [] 
        

        for img_path in sorted(img_paths):
            match = pattern.search(img_path)
            

            if match:

                pid, _ = map(int, match.groups()) 
                
                if pid == -1: 
                    continue  
                
                pid_container.add(pid)
            else:

                logger.debug(f"警告：文件未能匹配，跳过: {img_path}")

        pid2label = {pid: label for label, pid in enumerate(pid_container)}
        

        processed_count = 0

        for img_path in sorted(img_paths):
            match = pattern.search(img_path)
            

            if match:
                pid, camid = map(int, match.groups())
                
                if pid == -1: 
                    continue
                
                camid -= 1 
                
                if relabel: 

                    if pid not in pid2label:
                        logger.debug(f"错误：PID {pid} 不在 pid2label 中，跳过。")
                        continue
                    pid = pid2label[pid] 

                dataset.append((img_path, self.pid_begin + pid, camid, 1))
                processed_count += 1
                
        logger.debug(f"最终处理并添加到数据集的图像数量: {processed_count}")

        return dataset
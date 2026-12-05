
import logging
logger = logging.getLogger(__name__)

# encoding: utf-8
"""
@author:  Drinky Yan
@contact: yanjk3@mail2.sysu.edu.cn
"""
from .bases import BaseImageDataset
from .animals import Animal
from .petface_seprate import PetFace
from .petface import *
from datasets import wildlife71
from .market1501 import Market1501
from .msmt17 import MSMT17
from .veri import VeRi
from .vessel import Vessel
from .cute import CUTE
from .leopard import Leopard
from .wildlife71 import AllWildlife
from .gzgc import GZGC
from .uavveid import UAVVeID


from .cuhk03 import CUHK03
from .cuhksysu import CUHKSYSU
from .university1652 import University1652DS, University1652SD



_CombineDataset__factory = {

    "market1501": Market1501,
    "msmt17": MSMT17,
    "cuhksysu": CUHKSYSU,
    "cuhk03": CUHK03,

    "university1652ds": University1652DS,
    "university1652sd": University1652SD,

    "cute": CUTE,
    "leopard": Leopard,

    "veri": VeRi,
    "vessel": Vessel,
    "uavveid": UAVVeID,
    

    "panda": Animal,
    "elephant": Animal,
    "zebra": Animal,
    "shark": Animal,
    "tiger": Animal,
    "pigeon": Animal,
    "giraffe": Animal,

    "allwildlife": AllWildlife,
    "gzgc": GZGC,

    "chimp": PetFace,
    "chinchilla": PetFace,
    "degus": PetFace,
    "ferret": PetFace,
    "guineapig": PetFace,
    "hamster": PetFace,
    "hedgehog": PetFace,
    "javasparrow": PetFace,
    "parakeet": PetFace,
    "pig": PetFace,
    "rabbit": PetFace,
    "cat": PetFace,
    "dog": PetFace,

    'petface':  AllPetFace,

}

class CombineDataset(BaseImageDataset):
    def __init__(self, names, roots, combine_pid=True, **kwargs):
        super(CombineDataset, self).__init__()


        self.train_dict, train_statistic = {}, {}
        self.query_dict, query_statistic = {}, {}
        self.gallery_dict, gallery_statistic = {}, {}

        self.num_classes = 0
        self.num_queries = []
        self.num_marks = 0
        self.train = []

        # spe_id -> (#ids of this subset)
        self.speid2num_classes = {}

        self.pid_begin_of_subset = {}

        self.species_name_by_id = {}

        pid_begin = 0

        for i, dataset_name in enumerate(names):
            logger.info(f"Loading dataset {dataset_name}, path {roots[i]}")
            if dataset_name != "wildlife71":
                base = _CombineDataset__factory[dataset_name](
                    root=roots[i],
                    pid_begin=(pid_begin if combine_pid else 0),
                    verbose=False, **kwargs
                )

                self.train_dict[dataset_name] = base.train
                train_statistic[dataset_name] = self.get_imagedata_info(base.train)
                self.num_classes += train_statistic[dataset_name][0]
                self.query_dict[dataset_name] = base.query
                query_statistic[dataset_name] = self.get_imagedata_info(base.query)
                self.gallery_dict[dataset_name] = base.gallery
                gallery_statistic[dataset_name] = self.get_imagedata_info(base.gallery)


                try:
                    subset_min_pid = min(int(pid) for _, pid, *_ in base.train)
                except ValueError:
                    subset_min_pid = 0
                self.pid_begin_of_subset[dataset_name] = subset_min_pid


                if combine_pid:
                    pid_begin += train_statistic[dataset_name][0]
            else:

                datasets = _CombineDataset__factory[dataset_name](
                    root=roots[i],
                    pid_begin=(pid_begin if combine_pid else 0),
                    verbose=False, **kwargs
                )
                for species_name, sub in datasets.datasets.items():
                    self.train_dict[species_name] = sub.train
                    train_statistic[species_name] = self.get_imagedata_info(sub.train)
                    self.num_classes += train_statistic[species_name][0]
                    self.query_dict[species_name] = sub.query
                    query_statistic[species_name] = self.get_imagedata_info(sub.query)
                    self.gallery_dict[species_name] = sub.gallery
                    gallery_statistic[species_name] = self.get_imagedata_info(sub.gallery)

                    try:
                        subset_min_pid = min(int(pid) for _, pid, *_ in sub.train)
                    except ValueError:
                        subset_min_pid = 0
                    self.pid_begin_of_subset[species_name] = subset_min_pid

                if combine_pid:
                    pid_begin += datasets.num_pids


        ordered_names = list(self.train_dict.keys())
        self.species_num = len(ordered_names)
        for spe_id, name in enumerate(ordered_names):
            self.species_name_by_id[spe_id] = name
            self.speid2num_classes[spe_id] = train_statistic[name][0]



        self.gid2local_by_subset = {}   # subset name -> { global_pid: local_id }
        self.local2gid_by_subset = {}   # subset name -> [global_pid_of_local0, global_pid_of_local1, ...]
        for name in ordered_names:
            uniq_gids = sorted({ int(pid) for (_, pid, *_ ) in self.train_dict[name] })
            gid2local = { gid: li for li, gid in enumerate(uniq_gids) }
            self.gid2local_by_subset[name] = gid2local
            self.local2gid_by_subset[name] = uniq_gids


        self.train = []
        self.num_marks = 0
        for spe_id, name in enumerate(ordered_names):
            gid2local = self.gid2local_by_subset[name]
            for (img_path, p_id, cam_id, view_id) in self.train_dict[name]:
                gid = int(p_id)
                single_id = int(gid2local[gid])
                self.train.append(
                    (img_path, gid, int(cam_id), int(view_id),
                     int(spe_id), name, self.num_marks, single_id)
                )
                self.num_marks += 1

        # ==== [PATCH-MAP-1] speid2globalids：sid -> [gid_of_local0, gid_of_local1, ...] ====

        self.speid2globalids = {}
        for sid, name in enumerate(ordered_names):
            gids_sorted_by_local = self.local2gid_by_subset[name]
            self.speid2globalids[sid] = [int(g) for g in gids_sorted_by_local]


        logger.debug("--------------------------------------------")
        logger.debug("The combine dataset contains:")
        logger.debug(ordered_names)
        logger.debug("--------------------------------------------")
        logger.debug("Training set contains:")
        logger.debug("subset name             | # ids | # images | # cameras")
        for name in ordered_names:
            logger.debug((name + (24 - len(name)) * " " + "| "), end="")
#             print("{:5d} | {:8d} | {:9d}".format(
#                 train_statistic[name][0], train_statistic[name][1], train_statistic[name][2]
#             ))

        if combine_pid:
            total_train_stat = self.get_dataset_info(self.train)
            logger.debug("--------------------------------------------")
            logger.debug("The total training set contains:")
            logger.debug("# ids | # images | # cameras | # species")
#             print("{:5d} | {:8d} | {:8d} | {:8d}".format(
#                 total_train_stat[0], total_train_stat[1], total_train_stat[2], total_train_stat[4]
#             ))
        else:
            logger.debug("W/O combining pid, the training subsets are separate.")
        logger.debug("--------------------------------------------")

        logger.info("Query set contains:")
        logger.debug("subset                  | # ids | # images | # cameras")
        for name in ordered_names:
            logger.debug((name + (24 - len(name)) * " " + "| "), end="")
#             print("{:5d} | {:8d} | {:9d}".format(
#                 query_statistic[name][0], query_statistic[name][1], query_statistic[name][2]
#             ))
            self.num_queries.append(query_statistic[name][1])
        logger.debug("--------------------------------------------")

        logger.info("Gallery set contains:")
        logger.debug("subset                  | # ids | # images | # cameras")
        for name in ordered_names:
            logger.debug((name + (24 - len(name)) * " " + "| "), end="")
#             print("{:5d} | {:8d} | {:9d}".format(
#                 gallery_statistic[name][0], gallery_statistic[name][1], gallery_statistic[name][2]
#             ))
        logger.debug("--------------------------------------------")

    @staticmethod
    def get_dataset_info(data):
        pids, cams, vids, speids = [], [], [], []
        for _, pid, camid, vid, spe_id, *_ in data:
            pids.append(int(pid))
            cams.append(int(camid))
            vids.append(int(vid))
            speids.append(int(spe_id))
        return len(set(pids)), len(data), len(set(cams)), len(set(vids)), len(set(speids))
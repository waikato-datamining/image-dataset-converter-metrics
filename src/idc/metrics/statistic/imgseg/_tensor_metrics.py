import abc
import argparse
from typing import Union

import numpy as np
from wai.logging import LOGGING_WARNING

from idc.metrics.statistic import ImageStatistic, ImageStatisticList
from ._image_segmentation_statistic import TensorImageSegmentationImageStatistic
from ._tensor_metrics_utils import mean_dice_np, mean_iou_np, TYPES, TYPE_STANDARD


class BaseStatistic(TensorImageSegmentationImageStatistic, abc.ABC):
    """
    Ancestor for image-level statistics.
    """

    def __init__(self, metric_type: str = None, mean_per_class: bool = None,
                 logger_name: str = None, logging_level: str = LOGGING_WARNING):
        """
        Initializes the statistic.

        :param metric_type: how to evaluate
        :type metric_type: str
        :param mean_per_class: whether to calculate the mean per class
        :type mean_per_class: bool
        :param logger_name: the name to use for the logger
        :type logger_name: str
        :param logging_level: the logging level to use
        :type logging_level: str
        """
        super().__init__(logger_name=logger_name, logging_level=logging_level)
        self.metric_type = metric_type
        self.mean_per_class = mean_per_class

    def description(self) -> str:
        """
        Returns a description of the handler.

        :return: the description
        :rtype: str
        """
        return "Calculates " + self._statistic_name() + " for image segmentation data (per image). Uses 1.0 for the score. Based on: https://gist.github.com/ilmonteux/8340df952722f3a1030a7d937e701b5a"

    def _create_argparser(self) -> argparse.ArgumentParser:
        """
        Creates an argument parser. Derived classes need to fill in the options.

        :return: the parser
        :rtype: argparse.ArgumentParser
        """
        parser = super()._create_argparser()
        parser.add_argument("-t", "--metric_type", choices=TYPES, help="The type of metric to use.", default=TYPE_STANDARD, required=False)
        parser.add_argument("-c", "--mean_per_class", action="store_true", help="Whether to calculate the mean per class.")
        return parser

    def _apply_args(self, ns: argparse.Namespace):
        """
        Initializes the object with the arguments of the parsed namespace.

        :param ns: the parsed arguments
        :type ns: argparse.Namespace
        """
        super()._apply_args(ns)
        self.metric_type = ns.metric_type
        self.mean_per_class = ns.mean_per_class

    def initialize(self):
        """
        Initializes the processing, e.g., for opening files or databases.
        """
        super().initialize()
        if self.metric_type is None:
            self.metric_type = TYPE_STANDARD
        if self.mean_per_class is None:
            self.mean_per_class = False

    def calculate_stat(self, anns, preds) -> np.ndarray:
        """
        Calculates the statistic.

        :param anns: the list of annotations (list of tensors)
        :param preds: the list of predictions (list of tensors)
        :param meta: optional meta-data that is required for the calculation (domain-specific)
        :return: the generated statistic
        """
        raise NotImplementedError()

    def calculate(self, anns, preds, meta=None) -> Union[ImageStatistic, ImageStatisticList]:
        """
        Calculates the statistic from the tensors with annotations and predictions.

        :param anns: the list of annotations (list of tensors)
        :param preds: the list of predictions (list of tensors)
        :return: the generated statistic(s)
        :rtype: ImageStatistic or ImageStatisticList
        """
        # calculate
        mean = self.calculate_stat(anns, preds)

        # append result
        stats = []
        if self.mean_per_class:
            categories = meta["categories"] if (meta is not None) else None
            for i, m in enumerate(mean):
                if categories is not None:
                    stats.append(ImageStatistic(statistic=self._statistic_name() + "-" + categories[i], value=m))
                else:
                    stats.append(ImageStatistic(statistic=self._statistic_name() + "-label%d" % i, value=m))
        else:
            stats.append(ImageStatistic(statistic=self._statistic_name(), value=mean))

        if len(stats) == 0:
            raise Exception("No statistics calculated?")
        if len(stats) == 1:
            return stats[0]
        return ImageStatisticList(stats)


class IoU(BaseStatistic):

    def name(self) -> str:
        """
        Returns the name of the handler, used as sub-command.

        :return: the name
        :rtype: str
        """
        return "iou-is"

    def _statistic_name(self):
        """
        Returns the name for the statistic in the output.

        :return: the name
        :rtype: str
        """
        return "IoU"

    def calculate_stat(self, anns, preds) -> np.ndarray:
        """
        Calculates the statistic.

        :param anns: the list of annotations (list of tensors)
        :param preds: the list of predictions (list of tensors)
        :return: the generated statistic
        """
        return mean_iou_np(anns, preds, metric_type=self.metric_type, mean_per_class=self.mean_per_class)


class Dice(BaseStatistic):

    def name(self) -> str:
        """
        Returns the name of the handler, used as sub-command.

        :return: the name
        :rtype: str
        """
        return "dice-is"

    def _statistic_name(self):
        """
        Returns the name for the statistic in the output.

        :return: the name
        :rtype: str
        """
        return "Dice"

    def calculate_stat(self, anns, preds) -> np.ndarray:
        """
        Calculates the statistic.

        :param anns: the list of annotations (list of tensors)
        :param preds: the list of predictions (list of tensors)
        :return: the generated statistic
        """
        return mean_dice_np(anns, preds, metric_type=self.metric_type, mean_per_class=self.mean_per_class)

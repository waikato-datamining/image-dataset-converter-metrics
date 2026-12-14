# original code taken from here:
# https://gist.github.com/ilmonteux/8340df952722f3a1030a7d937e701b5a

import argparse
import logging
from typing import List, Union

import numpy as np
from wai.logging import LOGGING_WARNING

from idc.metrics.statistic import ImageStatistic, ImageStatisticList
from ._image_segmentation_statistic import TensorImageSegmentationImageStatistic


def metrics_np(y_true, y_pred, metric_name, metric_type: str = 'standard',
               drop_last: bool = True, mean_per_class: bool = False, logger: logging.Logger = None):
    """
    Compute mean metrics of two segmentation masks, via numpy.

    IoU(A,B) = |A & B| / (| A U B|)
    Dice(A,B) = 2*|A & B| / (|A| + |B|)

    Args:
        y_true: true masks, one-hot encoded.
        y_pred: predicted masks, either softmax outputs, or one-hot encoded.
        metric_name: metric to be computed, either 'iou' or 'dice'.
        metric_type: one of 'standard' (default), 'soft', 'naive'.
          In the standard version, y_pred is one-hot encoded and the mean
          is taken only over classes that are present (in y_true or y_pred).
          The 'soft' version of the metrics are computed without one-hot
          encoding y_pred.
          The 'naive' version return mean metrics where absent classes contribute
          to the class mean as 1.0 (instead of being dropped from the mean).
        drop_last = True: boolean flag to drop last class (usually reserved
          for background class in semantic segmentation)
        mean_per_class = False: return mean along batch axis for each class.
        logger = None: for logging intermediate results such as intersection, union
          (as number of pixels).
    Returns:
        IoU/Dice of y_true and y_pred, as a float, unless mean_per_class == True
          in which case it returns the per-class metric, averaged over the batch.

    Inputs are B*W*H*N tensors, with
        B = batch size,
        W = width,
        H = height,
        N = number of classes
    """

    assert y_true.shape == y_pred.shape, 'Input masks should be same shape, instead are {}, {}'.format(y_true.shape, y_pred.shape)
    assert len(y_pred.shape) == 4, 'Inputs should be B*W*H*N tensors, instead have shape {}'.format(y_pred.shape)

    flag_soft = (metric_type == 'soft')
    flag_naive_mean = (metric_type == 'naive')

    num_classes = y_pred.shape[-1]
    # if only 1 class, there is no background class and it should never be dropped
    drop_last = drop_last and num_classes > 1

    if not flag_soft:
        if num_classes > 1:
            # get one-hot encoded masks from y_pred (true masks should already be in correct format, do it anyway)
            y_pred = np.array([np.argmax(y_pred, axis=-1) == i for i in range(num_classes)]).transpose(1, 2, 3, 0)
            y_true = np.array([np.argmax(y_true, axis=-1) == i for i in range(num_classes)]).transpose(1, 2, 3, 0)
        else:
            y_pred = (y_pred > 0).astype(int)
            y_true = (y_true > 0).astype(int)

    # intersection and union shapes are batch_size * n_classes (values = area in pixels)
    axes = (1, 2)  # W,H axes of each image
    intersection = np.sum(np.abs(y_pred * y_true), axis=axes)  # or, np.logical_and(y_pred, y_true) for one-hot
    mask_sum = np.sum(np.abs(y_true), axis=axes) + np.sum(np.abs(y_pred), axis=axes)
    union = mask_sum - intersection  # or, np.logical_or(y_pred, y_true) for one-hot

    if logger is not None:
        logger.info('intersection (pred*true), intersection (pred&true), union (pred+true-inters), union (pred|true)')
        logger.info(f"{intersection} {np.sum(np.logical_and(y_pred, y_true), axis=axes)} {union} {np.sum(np.logical_or(y_pred, y_true), axis=axes)}")

    smooth = .001
    iou = (intersection + smooth) / (union + smooth)
    dice = 2 * (intersection + smooth) / (mask_sum + smooth)

    metric = {'iou': iou, 'dice': dice}[metric_name]

    # define mask to be 0 when no pixels are present in either y_true or y_pred, 1 otherwise
    mask = np.not_equal(union, 0).astype(int)
    # mask = 1 - np.equal(union, 0).astype(int) # True = 1

    if drop_last:
        metric = metric[:, :-1]
        mask = mask[:, :-1]

    # return mean metrics: remaining axes are (batch, classes)
    # if mean_per_class, average over batch axis only
    # if flag_naive_mean, average over absent classes too
    if mean_per_class:
        if flag_naive_mean:
            return np.mean(metric, axis=0)
        else:
            # mean only over non-absent classes in batch (still return 1 if class absent for whole batch)
            return (np.sum(metric * mask, axis=0) + smooth) / (np.sum(mask, axis=0) + smooth)
    else:
        if flag_naive_mean:
            return np.mean(metric)
        else:
            # mean only over non-absent classes
            class_count = np.sum(mask, axis=0)
            return np.mean(np.sum(metric * mask, axis=0)[class_count != 0] / (class_count[class_count != 0]))


def mean_iou_np(y_true, y_pred, **kwargs):
    """
    Compute mean Intersection over Union of two segmentation masks, via numpy.

    Calls metrics_np(y_true, y_pred, metric_name='iou'), see there for allowed kwargs.
    """
    return metrics_np(y_true, y_pred, metric_name='iou', **kwargs)


def mean_dice_np(y_true, y_pred, **kwargs):
    """
    Compute mean Dice coefficient of two segmentation masks, via numpy.

    Calls metrics_np(y_true, y_pred, metric_name='dice'), see there for allowed kwargs.
    """
    return metrics_np(y_true, y_pred, metric_name='dice', **kwargs)


STATISTIC_IOU = "iou"
STATISTIC_DICE = "dice"
STATISTICS = [
    STATISTIC_IOU,
    STATISTIC_DICE,
]

TYPE_STANDARD = "standard"
TYPE_SOFT = "soft"
TYPE_NAIVE = "naive"
TYPES = [
    TYPE_STANDARD,
    TYPE_SOFT,
    TYPE_NAIVE,
]


class MeanStatistics(TensorImageSegmentationImageStatistic):
    """
    Calculates the specified mean statistics for image segmentation data.
    """

    def __init__(self, statistics: List[str] = None, metric_type: str = None, mean_per_class: bool = None,
                 logger_name: str = None, logging_level: str = LOGGING_WARNING):
        """
        Initializes the filter.

        :param statistics: the statistics to generate
        :type statistics: list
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
        self.statistics = statistics
        self.metric_type = metric_type
        self.mean_per_class = mean_per_class

    def name(self) -> str:
        """
        Returns the name of the handler, used as sub-command.

        :return: the name
        :rtype: str
        """
        return "mean-stats-is"

    def description(self) -> str:
        """
        Returns a description of the handler.

        :return: the description
        :rtype: str
        """
        return "Calculates the specified mean statistics for image segmentation data. Uses 1.0 for the score. Based on: https://gist.github.com/ilmonteux/8340df952722f3a1030a7d937e701b5a"

    def _create_argparser(self) -> argparse.ArgumentParser:
        """
        Creates an argument parser. Derived classes need to fill in the options.

        :return: the parser
        :rtype: argparse.ArgumentParser
        """
        parser = super()._create_argparser()
        parser.add_argument("-s", "--statistic", choices=STATISTICS, help="The statistic(s) to compute.", default=None, required=True, nargs="+")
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
        self.statistics = ns.statistic
        self.metric_type = ns.metric_type
        self.mean_per_class = ns.mean_per_class

    def _statistic_name(self):
        """
        Returns the name for the statistic in the output.

        :return: the name
        :rtype: str
        """
        return "AP"

    def initialize(self):
        """
        Initializes the processing, e.g., for opening files or databases.
        """
        super().initialize()
        if (self.statistics is None) or (len(self.statistics) == 0):
            self.statistics = [STATISTIC_IOU]
        if self.metric_type is None:
            self.metric_type = TYPE_STANDARD
        if self.mean_per_class is None:
            self.mean_per_class = False

    def calculate(self, anns, preds, meta=None) -> Union[ImageStatistic, ImageStatisticList]:
        """
        Calculates the statistic from the tensors with annotations and predictions.

        :param anns: the list of annotations (list of tensors)
        :param preds: the list of predictions (list of tensors)
        :param meta: optional meta-data that is required for the calculation (domain-specific)
        :return: the generated statistic(s)
        :rtype: DatasetStatistic or DatasetStatisticList
        """
        stats = []
        for stat in self.statistics:
            # calculate
            if stat == STATISTIC_IOU:
                mean = mean_iou_np(anns, preds, metric_type=self.metric_type, mean_per_class=self.mean_per_class)
            elif stat == STATISTIC_DICE:
                mean = mean_dice_np(anns, preds, metric_type=self.metric_type, mean_per_class=self.mean_per_class)
            else:
                raise Exception("Unhandled statistic: %s" % stat)

            # append result
            if self.mean_per_class:
                categories = meta["categories"] if (meta is not None) else None
                for i, m in enumerate(mean):
                    if categories is not None:
                        stats.append(ImageStatistic(image_name="TODO", statistic=stat + "-" + categories[i], value=m))
                    else:
                        stats.append(ImageStatistic(statistic=stat + "-label%d" + i, value=m))
            else:
                stats.append(ImageStatistic(statistic=stat, value=mean))

        if len(stats) == 0:
            raise Exception("No statistics calculated?")
        if len(stats) == 1:
            return stats[0]
        return ImageStatisticList(stats)

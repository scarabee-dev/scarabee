from .._scarabee.geo import SourceRegion
from collections.abc import Callable
import random


class SourceRegionColorSelector:
    """
    Finds the color to use for a SourceRegion when generating an SVG plot.

    Attributes
    ----------
    key_func : Callable[[SourceRegion], int | str]
        A function-like object that takes a SourceRegion, and returns the
        key used to identify the SourceRegion, either an int or a string.
    color_dict : dict[int | str, str]
        Dictionary to convert from the key returned by key_func to the
        string containing the color.
    default_color : str | None
        Default color to use for an unknown SourceRegion.
    """

    def __init__(
        self,
        key_func: Callable[[SourceRegion], int | str] = lambda sr: sr.id,
        color_dict: dict[int | str, str] = {},
        default_color: str | None = None,
    ):
        """
        Creates a SourceRegionColorSelector for generating SVG plots.

        If default_color is None, a random color will be created for each
        encountered unknown key. Otherwise, new unecountered keys will be set
        to default_color.

        Parameters
        ----------
        key_func : Callable[[SourceRegion], int | str]
            A function-like object that takes a SourceRegion, and returns the
            key used to identify the SourceRegion, either an int or a string.
            Default value is a function to return the ID of the SourceRegion.
        color_dict : dict[int | str, str]
            Dictionary to convert from the key returned by key_func to the
            string containing the color.
        default_color : str | None
            Default color to use for an unknown SourceRegion.
            Default value is None.
        """
        self.key_func = key_func
        self.color_dict = color_dict
        self.default_color = default_color

    def get_color(self, sr: SourceRegion) -> str:
        """
        Obtains the color for a SourceRegion.

        Parameters
        ----------
        sr : SourceRegion
            Source region for which to find the color.

        Returns
        -------
        str
            String with the color definition.
        """
        key = self.key_func(sr)
        if not key in self.color_dict:
            if self.default_color is not None:
                return self.default_color
            else:
                self.color_dict[key] = f"#{random.randint(0, 0xFFFFFF):06x}"
        return self.color_dict[key]

    def __call__(self, sr: SourceRegion) -> str:
        return self.get_color(sr)

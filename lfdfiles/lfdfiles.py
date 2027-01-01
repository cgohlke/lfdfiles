# lfdfiles.py

# Copyright (c) 2012-2027, Christoph Gohlke
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

# Any code or documentation derived from this source or its documentation,
# including ports, translations, and reimplementations, whether produced by
# humans or AI, MUST retain the above copyright notice and the license text.

"""Laboratory for Fluorescence Dynamics (LFD) file formats.

Lfdfiles is a Python library and console script for reading, writing,
converting, and viewing many of the proprietary file formats used
to store experimental data and metadata at the
`Laboratory for Fluorescence Dynamics <https://www.lfd.uci.edu/>`_.
Supported formats include:

- SimFCS VPL, VPP, JRN, BIN, INT, CYL, REF, BH, BHZ, B64, I64, Z64, R64
- GLOBALS LIF, ASCII
- CCP4 MAP
- Vaa3D RAW
- Bio-Rad(r) PIC
- ISS Vista IFLI, IFI, TDFLIM
- FlimFast FLIF

:Author: `Christoph Gohlke <https://www.cgohlke.com>`_
:License: BSD-3-Clause
:Version: 2027.1.1
:DOI: `10.5281/zenodo.8384166 <https://doi.org/10.5281/zenodo.8384166>`_

Quickstart
----------

Install the lfdfiles package and all dependencies from the
`Python Package Index <https://pypi.org/project/lfdfiles/>`_::

    python -m pip install -U "lfdfiles[all]"

Print the console script usage::

    python -m lfdfiles --help

See `Examples`_ and `Documentation <https://www.cgohlke.com/docs/lfdfiles/>`_
for using the programming interface.

Source code and support are available on
`GitHub <https://github.com/cgohlke/lfdfiles>`_.

Requirements
------------

This revision was tested with the following requirements and dependencies
(other versions may work):

- `CPython <https://www.python.org>`_ 3.12.10, 3.13.17, 3.14.11, 3.15.3 64-bit
- `Numpy <https://pypi.org/project/numpy>`_ 2.6.0
- `Tifffile <https://pypi.org/project/tifffile/>`_ 2027.1.1
- `Matplotlib <https://pypi.org/project/matplotlib/>`_ 3.11.2
  (optional, for plotting)
- `Click <https://pypi.python.org/pypi/click>`_ 8.5.1
  (optional, for command line apps)

Revisions
---------

2027.1.1

- Add partial support for MRC2014.
- Improve type annotations and documentation.

2026.10.15

- Improve reading ISS IFI files.
- Use struct.unpack_from where possible.
- Fix reading big-endian CCP4 map headers.
- Fix convert CLI passing unsupported compress argument to TiffWriter.
- Warn about trailing bytes in ISS IFI files.

2026.6.24

- Add VistaTdflim class for reading ISS Vista TDFLIM files.
- Support Python 3.15.

2026.4.30

- Remove FlimboxFbd, FlimboxFbf, and FlimboxFbs (breaking; use fbdfile).
- Remove CziFile, NetpbmFile, OifFile, and TiffFile wrappers (breaking).
- Add typed __init__ overrides to subclasses with class-specific parameters.
- Drop support for numpy 2.0 (SPEC0).

2026.3.18

- Replace LfdFileRegistry metaclass with __init_subclass__.
- Add LfdFile.open classmethod as typed factory for auto-detection.
- Add LfdFile._probe classmethod for cheap file pre-screening.
- Add asarray overrides with typed signatures to select subclasses.
- Convert _components to classmethod.
- Drop support for Python 3.11.

2026.1.14

- …

Refer to the CHANGES file for older revisions.

Notes
-----

The API is not stable yet and might change between revisions.

Many of the LFD file formats are not documented and might change arbitrarily.
This implementation is mostly based on reverse engineering existing files.
No guarantee can be made as to the correctness of code and documentation.

Experimental data are often stored in plain binary files with metadata
available in separate, human readable journal files (``.jrn``).

Unless specified otherwise, data are stored in little-endian, C contiguous
order.

The FLIMbox functionality has been moved to the
`fbdfile <https://pypi.org/project/fbdfile/>`_ package.

The Laboratory for Fluorescence Dynamics (LFD) was a national research
resource center for biomedical fluorescence spectroscopy funded by the
National Institutes of Health from 1986 to 2022 (grant P41GM103540).

References
----------

The following software is referenced in this module:

1.  `SimFCS <https://www.lfd.uci.edu/globals/>`_, a.k.a. Globals for
    Images, is software for fluorescence image acquisition, analysis, and
    simulation, developed by Enrico Gratton at UCI.
2.  `Globals <https://www.lfd.uci.edu/globals/>`_, a.k.a. Globals for
    Spectroscopy, is software for the analysis of multiple files from
    fluorescence spectroscopy, developed by Enrico Gratton at UIUC and UCI.
3.  ImObj is software for image analysis, developed by LFD at UIUC.
    Implemented on Win16.
4.  `FlimFast <https://www.cgohlke.com/flimfast/>`_ is software for
    frequency-domain, full-field, fluorescence lifetime imaging at video
    rate, developed by Christoph Gohlke at UIUC.
5.  `FLImage <https://www.cgohlke.com/#software>`_ is software for
    frequency-domain, full-field, fluorescence lifetime imaging, developed
    by Christoph Gohlke at UIUC. Implemented in LabVIEW.
6.  FLIez is software for frequency-domain, full-field, fluorescence
    lifetime imaging, developed by Glen Redford at UIUC.
7.  Flie is software for frequency-domain, full-field, fluorescence
    lifetime imaging, developed by Peter Schneider at MPIBPC.
    Implemented on a Sun UltraSPARC.
8.  `FLOP97 <https://www.cgohlke.com/#software>`__ is software for
    frequency-domain, cuvette, fluorescence lifetime measurements, developed
    by Christoph Gohlke at MPIBPC. Implemented in LabVIEW.
9.  `VistaVision <http://www.iss.com/microscopy/software/vistavision.html>`_
    is commercial software for instrument control, data acquisition and data
    processing by ISS Inc (Champaign, IL).
10. `Vaa3D <https://github.com/Vaa3D>`_ is software for multi-dimensional
    data visualization and analysis, developed by the Hanchuan Peng group at
    the Allen Institute.
11. `Voxx <https://voxx.sitehost.iu.edu/>`_ is a volume rendering program
    for 3D microscopy, developed by Jeff Clendenon et al. at the Indiana
    University.
12. `CCP4 <https://www.ccp4.ac.uk/>`_, the Collaborative Computational Project
    No. 4, is software for macromolecular X-Ray crystallography.

Examples
--------

Create a Bio-Rad PIC file from a NumPy array:

>>> data = numpy.arange(1000000).reshape((100, 100, 100)).astype('u1')
>>> bioradpic_write(TEMP / '_biorad.pic', data)

Read the volume data from the PIC file as NumPy array, and access metadata:

>>> with BioradPic(TEMP / '_biorad.pic') as f:
...     f.shape
...     f.spacing
...     data = f.asarray()
...
(100, 100, 100)
(1.0, 1.0, 1.0)

Convert the PIC file to a compressed TIFF file:

>>> with BioradPic(TEMP / '_biorad.pic') as f:
...     f.totiff(TEMP / '_biorad.tif', compression='zlib')
...

"""

from __future__ import annotations

__version__ = '2027.1.1'

__all__ = [
    'FILE_EXTENSIONS',
    'BioradPic',
    'Ccp4Map',
    'FlieOut',
    'FliezDb2',
    'FliezI16',
    'FlimageBin',
    'FlimfastFlif',
    'GlobalsAscii',
    'GlobalsLif',
    'LfdFile',
    'LfdFileError',
    'LfdFileSequence',
    'RawPal',
    'SimfcsB64',
    'SimfcsBh',
    'SimfcsBhz',
    'SimfcsBin',
    'SimfcsCyl',
    'SimfcsFit',
    'SimfcsGpSeries',
    'SimfcsI64',
    'SimfcsInt',
    'SimfcsIntPhsMod',
    'SimfcsJrn',
    'SimfcsR64',
    'SimfcsRaw',
    'SimfcsRef',
    'SimfcsVpl',
    'SimfcsVpp',
    'SimfcsZ64',
    'Vaa3dRaw',
    'VistaIfi',
    'VistaIfli',
    'VistaTdflim',
    'VoxxMap',
    '__version__',
    'bioradpic_write',
    'ccp4map_write',
    'convert2tiff',
    'simfcsb64_write',
    'simfcsi64_write',
    'simfcsr64_write',
    'simfcsz64_write',
    'vaa3draw_write',
    'voxxmap_write',
]

import contextlib
import logging
import math
import os
import re
import struct
import sys
import warnings
import zipfile
import zlib
from typing import IO, TYPE_CHECKING, override

import numpy
from tifffile import (
    FileSequence,
    TiffWriter,
    askopenfilename,
    astype,
    imshow,
    parse_kwargs,
    product,
    update_kwargs,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from types import ModuleType, TracebackType
    from typing import Any, ClassVar, Literal, Self

    from matplotlib.figure import Figure
    from numpy.typing import ArrayLike, DTypeLike, NDArray

# delay import optional modules
pyplot: ModuleType | None = None
cycler: ModuleType | None = None


def import_pyplot(*, fail: bool = True) -> bool:
    """Import ``matplotlib.pyplot``."""
    global pyplot  # noqa: PLW0603
    global cycler  # noqa: PLW0603

    if pyplot is not None:
        return True
    try:
        import cycler as cyclr
        from matplotlib import pyplot as plt

        pyplot = plt
        cycler = cyclr
    except ImportError:
        if fail:
            raise
        return False
    return True


class LfdFileError(ValueError):
    """Exception to indicate invalid LFD files.

    Parameters:
        arg:
            Error message or LfdFile instance where error occurred.
        msg:
            Additional error message.

    """

    def __init__(self, arg: LfdFile | str = '', /, msg: str = '') -> None:
        if isinstance(arg, LfdFile):
            arg = f'invalid {arg.__class__.__name__} file'
        if msg:
            arg = f'{arg}: {msg}' if arg else msg
        ValueError.__init__(self, arg)


class LfdFile:
    """Base class for reading LFD files.

    Open file(s) and read headers and metadata.

    Parameters:
        filename:
            Name of file to open.
        validate:
            ``filename`` must match :py:attr:`LfdFile._filepattern`.
        components:
            Open all component files found.
        _offset:
            Initial position of file pointer.
        **kwargs:
            Arguments passed to :py:meth:`LfdFile._init`.

    Examples:
        >>> with LfdFile(DATA / 'flimfast.flif') as f:
        ...     type(f)
        ...
        <class '...FlimfastFlif'>

    """

    _registry: ClassVar[list[type[LfdFile]]] = []
    """Registered LfdFile subclasses.

    :meta private:

    """

    @override
    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls.__name__[:7] != 'LfdFile':
            LfdFile._registry.append(cls)

    _filemode: ClassVar[str] = 'rb'
    """File open mode.

    :meta public:

    """

    _fileencoding: ClassVar[str | None] = None
    """Text file encoding.

    :meta public:

    """

    _filepattern: ClassVar[str] = r'.*'
    """Regular expression pattern matching valid file names.

    :meta public:

    """
    _filesizemin: ClassVar[int] = 16
    """Minimum file size.

    :meta public:

    """
    _noplot: ClassVar[bool] = False
    """Plotting disabled.

    :meta public:

    """
    _figureargs: ClassVar[dict[str, Any]] = {'figsize': (6, 8.5)}
    """Arguments passed to ``pyplot.figure``.

    :meta public:

    """

    _probe_priority: ClassVar[int] = 0
    """Priority for probing order. Higher values are tried later.

    :meta private:

    """

    # instance attributes
    shape: tuple[int, ...] | None
    """Shape of data array contained in file."""

    dtype: numpy.dtype[Any] | None
    """Type of array data contained in file."""

    axes: str | None
    """Character codes of array axes."""

    components: list[tuple[str, LfdFile]]
    """Component file labels and instances."""

    _fh: Any
    _pos: int | None
    _offset: int | None
    _fsize: int | None
    _filename: str
    _filepath: str

    @classmethod
    def _probe(
        cls,
        filename: os.PathLike[Any] | str,
        /,
    ) -> bool:
        """Return whether ``filename`` may be readable by this class.

        Perform cheap pre-screening based on filename pattern and file size.
        Subclasses with magic bytes may override this for more specific
        checks.

        :meta private:

        """
        fname = os.path.basename(os.fspath(filename))
        if not re.search(cls._filepattern, fname, re.IGNORECASE):
            return False
        try:
            fsize = os.path.getsize(filename)
        except OSError:
            return False
        return fsize >= cls._filesizemin

    @classmethod
    def open(
        cls,
        filename: os.PathLike[Any] | str,
        /,
        *,
        registry: Sequence[type[LfdFile]] | None = None,
        skip: set[type[LfdFile]] | None = None,
        validate: bool = True,
        **kwargs: Any,
    ) -> LfdFile:
        """Return LfdFile subclass instance that can read ``filename``.

        Iterate registered LfdFile subclasses and return an instance of
        the first class that can successfully open the file.

        Parameters:
            filename:
                Name of file to open.
            registry:
                Sequence of LfdFile subclasses to try.
                If ``None``, use all registered subclasses.
            skip:
                Set of LfdFile subclasses to skip when probing.
                If ``None`` and ``validate`` is ``False``, skip overly
                generic formats.
            validate:
                ``filename`` must match the class's file pattern.
            **kwargs:
                Arguments passed to subclass constructor.

        Raises:
            LfdFileError:
                If no registered class can open *filename*.

        Examples:
            >>> with LfdFile.open(DATA / 'flimfast.flif') as f:
            ...     type(f)
            ...
            <class '...FlimfastFlif'>

        """
        if registry is None:
            registry = LfdFile._registry
        if skip is None:
            skip = set()
            if not validate:
                skip.update((SimfcsBh, SimfcsCyl, FliezI16))
        exceptions: list[str] = []
        for lfdfile in registry:
            if lfdfile in skip:
                continue
            try:
                with lfdfile(filename, validate=validate, **kwargs):
                    pass
            except FileNotFoundError:
                raise
            except Exception as exc:
                if 'does not match' not in str(exc):
                    import traceback

                    exceptions.append(
                        f'\n{lfdfile.__name__}\n\n{traceback.format_exc()}'
                    )
                continue
            else:
                return lfdfile(filename, validate=validate, **kwargs)
        msg = '\n'.join(
            ('failed to read file using any LfdFile class.', *exceptions)
        )
        raise LfdFileError(msg)

    @override
    def __new__(
        cls,
        filename: os.PathLike[Any] | str,
        /,
        **kwargs: Any,
    ) -> Self:
        """Return LfdFile subclass instance that can open filename."""
        if cls is not LfdFile:
            return object.__new__(cls)

        update_kwargs(kwargs, validate=True)
        kwargs2 = parse_kwargs(kwargs, registry=None, skip=None)
        validate = kwargs['validate']
        registry = kwargs2['registry']
        skip = kwargs2['skip']

        if registry is None:
            registry = LfdFile._registry
        if skip is None:
            skip = set()
            if not validate:
                # skip formats that are too generic
                skip.update((SimfcsBh, SimfcsCyl, FliezI16))
        exceptions = []
        for lfdfile in registry:
            if lfdfile in skip:
                continue
            try:
                with lfdfile(filename, **kwargs):
                    pass
            except FileNotFoundError:
                raise
            except Exception as exc:
                if 'does not match' not in str(exc):
                    import traceback

                    exceptions.append(
                        f'\n{lfdfile.__name__}\n\n{traceback.format_exc()}'
                    )
                continue
            else:
                return super().__new__(lfdfile)  # type: ignore[no-any-return]
        msg = '\n'.join(
            ('failed to read file using any LfdFile class.', *exceptions)
        )
        raise LfdFileError(msg)

    def __init__(
        self,
        filename: os.PathLike[Any] | str,
        /,
        *,
        _offset: int = 0,
        **kwargs: Any,
    ) -> None:
        kwargs2 = parse_kwargs(kwargs, validate=True, components=True)
        components = bool(kwargs2['components'])
        validate = bool(kwargs2['validate'])
        self.shape = None
        self.dtype = None
        self.axes = None
        self._pos = None
        self._fsize = None
        self._offset = _offset

        self._filepath, self._filename = os.path.split(os.fspath(filename))
        components_ = self._components(self._filename) if components else []
        if validate:
            self._valid_name()
        if components_:
            self._fh = None
            # verify file name is a component
            for _label, fname in components_:
                if fname.lower() == self._filename.lower():
                    break
            else:
                msg = 'not a component file'
                raise LfdFileError(self, msg)
            # try to open file using all registered classes
            component_list: list[tuple[str, LfdFile]] = []
            for label, fname in components_:
                try:
                    lfdfile = self.__class__(
                        os.path.join(self._filepath, fname),
                        validate=validate,
                        components=False,
                        _offset=_offset,
                    )
                except Exception:  # noqa: S112
                    continue
                component_list.append((label, lfdfile))
            if not component_list:
                msg = 'no component files found'
                raise LfdFileError(self, msg)
            self.components = component_list
            lfdfile = component_list[0][1]  # first component
            if lfdfile.shape is None:
                msg = 'no shape'
                raise LfdFileError(self, msg)
            self.shape = (len(component_list), *lfdfile.shape)
            self.dtype = lfdfile.dtype
            if lfdfile.axes is not None:
                self.axes = 'S' + lfdfile.axes
        else:
            self.components = []
            self._fh = open(  # noqa: SIM115
                filename, self._filemode, encoding=self._fileencoding
            )
            self._fh.seek(_offset)
            try:
                size = len(self._fh.read(self._filesizemin))
            except Exception as exc:
                self._fh.close()
                self._fh = None
                msg = 'not a text file'
                raise LfdFileError(self, msg) from exc
            if size != self._filesizemin:
                self._fh.close()
                self._fh = None
                msg = 'file is too small'
                raise LfdFileError(self, msg)
            self._fh.seek(_offset)
            try:
                self._init(**kwargs)
            except Exception:
                if self._fh is not None:
                    self._fh.close()
                    self._fh = None
                raise
            if self._fh is not None:
                self._pos = self._fh.tell()

    @override
    def __repr__(self) -> str:
        offset = f' @{self._offset}' if self._offset else ''
        filename = os.path.split(os.path.normcase(self.filename))[-1]
        return f'<{self.__class__.__name__} {filename!r}{offset}>'

    @override
    def __str__(self) -> str:
        s = [repr(self)]
        if self.components:
            components = ', '.join(i for i, c in self.components)
            s.append(f'components: {components}')
        if self.axes is not None:
            s.append(f'axes: {self.axes}')
        if self.shape is not None:
            s.append(f'shape: {self.shape}')
        if self.dtype is not None:
            s.append(f'dtype: {numpy.dtype(self.dtype)}')
        _str = self._str()  # pylint: disable=assignment-from-no-return
        if _str:
            s.append(_str)
        return indent(*s)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close file handle.

        Call :py:meth:`LfdFile._close`.

        """
        with contextlib.suppress(Exception):
            self._close()
        if self._fh:
            self._fh.close()
            self._fh = None
        for _, component in self.components:
            component.close()

    def asarray(self, *args: Any, **kwargs: Any) -> NDArray[Any]:
        """Return data in file(s) as NumPy array.

        Parameters:
            **kwargs:
                Arguments passed to :py:meth:`LfdFile._asarray`.

        """
        if self.components:
            data = [c.asarray(*args, **kwargs) for _, c in self.components]
            return numpy.array(data).squeeze()
        self._seek()
        return self._asarray(*args, **kwargs)

    def totiff(
        self,
        filename: os.PathLike[Any] | str | None = None,
        /,
        **kwargs: Any,
    ) -> None:
        """Write image(s) and metadata to TIFF file.

        Parameters:
            filename:
                Name of TIFF file to write.
            **kwargs:
                Arguments passed to :py:meth:`LfdFile._totiff`.

        """
        if filename is None:
            filename = os.path.join(self._filepath, self._filename) + '.tif'
        kwargs2 = parse_kwargs(
            kwargs, imagej=False, ome=None, bigtiff=False, byteorder='<'
        )
        update_kwargs(kwargs, photometric='minisblack', software='lfdfiles')
        with TiffWriter(filename, **kwargs2) as tif:
            if self.components:
                for label, component in self.components:
                    kwargs2 = parse_kwargs(kwargs, description=label)
                    component._totiff(tif, **kwargs2)
            else:
                self._totiff(tif, **kwargs)

    def show(self, **kwargs: Any) -> None:
        """Display data in matplotlib figure.

        Parameters:
            **kwargs:
                Arguments passed to :py:meth:`LfdFile._plot`.

        """
        if self._noplot:
            return
        import_pyplot()
        assert pyplot is not None
        figure = pyplot.figure(facecolor='w', **self._figureargs)
        with contextlib.suppress(Exception):
            figure.canvas.manager.window.title('LfdFiles - ' + self._filename)
        self._plot(figure, **kwargs)
        pyplot.show()

    @property
    def filename(self) -> str:
        """Name of file."""
        return os.path.join(self._filepath, self._filename)

    @property
    def size(self) -> int | None:
        """Number of elements in data array."""
        if self.shape is None:
            return None
        return product(self.shape)

    @property
    def ndim(self) -> int | None:
        """Number of dimensions in data array."""
        if self.shape is None:
            return None
        return len(self.shape)

    def _init(self, **kwargs: Any) -> None:
        """Validate file and read metadata.

        :meta public:

        """

    def _close(self) -> None:
        """Free any allocated resources.

        :meta public:

        """

    @classmethod
    def _components(cls, filename: str, /) -> list[tuple[str, str]]:
        """Return possible names of component files.

        :meta public:

        """
        del filename
        return []

    def _asarray(self, **kwargs: Any) -> NDArray[Any]:
        """Read data from file and return as NumPy array.

        :meta public:

        """
        raise NotImplementedError

    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image and metadata to TIFF file.

        :meta public:

        """
        raise NotImplementedError

    def _plot(self, figure: Figure, /, **kwargs: Any) -> None:
        """Display data in matplotlib figure.

        :meta public:

        """
        assert pyplot is not None
        update_kwargs(kwargs, cmap='viridis')
        pyplot.subplots_adjust(bottom=0.07, top=0.93)
        try:
            data = self.asarray()
            if isinstance(data, tuple):  # type: ignore[unreachable]
                data = data[0]  # type: ignore[unreachable]
            ndim = data.ndim
        except Exception as exc:
            warnings.warn(str(exc), stacklevel=2)
            ndim = None
        if ndim == 1:
            # plot line and histogram
            ax = pyplot.subplot2grid((3, 1), (0, 0), colspan=2, rowspan=2)
            ax.set_title(self._filename)
            ax.plot(data[:4096])
            ax = pyplot.subplot2grid((3, 1), (2, 0))
            ax.set_title('Histogram')
            ax.hist(data)
        elif ndim == 2:
            # plot image and histogram
            ax = pyplot.subplot2grid((3, 1), (0, 0), colspan=2, rowspan=2)
            ax.set_title(self._filename)
            ax.imshow(data, **kwargs)
            ax = pyplot.subplot2grid((3, 1), (2, 0))
            ax.set_title('Histogram')
            if data.dtype.kind in 'iu':
                bins = max(4, data.max() - data.min())
            else:
                bins = 64
            hist, bins = numpy.histogram(data, bins=bins)
            width = 0.7 * (bins[1] - bins[0])
            center = (bins[:-1] + bins[1:]) / 2
            ax.bar(center, hist, align='center', width=width)
        elif ndim == 3:
            # plot MIP and mean of images
            image = numpy.max(data, axis=0)
            mean = numpy.mean(data, axis=(1, 2))
            ax = pyplot.subplot2grid((3, 1), (0, 0), colspan=2, rowspan=2)
            ax.set_title(self._filename + ' (MIP)')
            ax.imshow(image, **kwargs)
            ax = pyplot.subplot2grid((3, 1), (2, 0))
            ax.set_title('Mean')
            ax.set_xlim([0, len(mean) - 1])
            ax.plot(mean)
        else:
            pyplot.title("don't know how to plot the data")

    def _str(self) -> str | None:
        """Return extra information about file.

        :meta public:

        """

    def _seek(self) -> None:
        """Seek file handle to data position.

        :meta private:

        """
        if self._fh is not None and self._pos is not None:
            self._fh.seek(self._pos)

    def _valid_name(self) -> None:
        """Raise LfdFileError if filename does not match ``_filepattern``.

        Re :py:attr:`LfdFile._filepattern`.

        """
        if not self._filepattern or self._filepattern == r'.*':
            return
        if re.search(self._filepattern, self._filename, re.IGNORECASE) is None:
            msg = (
                f'.\n    File name {self._filename!r} '
                f'does not match {self._filepattern!r}'
            )
            raise LfdFileError(self, msg)

    def _decompress_header(
        self, max_length: int, /, max_read: int = 256
    ) -> bytes:
        """Return first uncompressed bytes of Zlib compressed file."""
        data = self._fh.read(max_read)
        self._fh.seek(0)
        if not data.startswith(b'\x78\x9c'):
            raise LfdFileError(self, 'not a Zlib compressed file')
        decompressor = zlib.decompressobj()
        return decompressor.decompress(data, max_length)

    def _fstat(self) -> os.stat_result:
        """Return status of open file."""
        return os.fstat(self._fh.fileno())

    @property
    def _filesize(self) -> int:
        """File size in bytes."""
        if self._fsize is None:
            pos = self._fh.tell()
            self._fh.seek(0, 2)
            self._fsize = self._fh.tell()
            self._fh.seek(pos)
        return self._fsize


class LfdFileSequence(FileSequence):
    r"""Series of LFD files.

    Parameters:
        files:
            Glob filename pattern or sequence of file names.
        imread:
            Class or function to read image array from single file.
        pattern:
            Regular expression pattern matching axes names and chunk indices
            in file names.
        container:
            Name or open instance of ZIP file in which files are stored.
        sort:
            Function to sort file names if ``files`` is a pattern.
            If ``False``, disable sorting.

    Examples:
        >>> ims = LfdFileSequence(
        ...     DATA / 'gpint/v*.int',
        ...     pattern=r'v(?P<Channel>\d)(?P<Image>\d*).int',
        ...     imread=SimfcsInt,
        ... )
        >>> ims.axes
        'CI'
        >>> data = ims.asarray()
        >>> data.shape
        (2, 135, 256, 256)
        >>> ims.close()

    """

    _readfunction: ClassVar[
        type[LfdFile] | Callable[..., NDArray[Any]] | None
    ] = None
    """Function or class to read image array from single file.

    :meta public:

    """

    _indexpattern: ClassVar[str | None] = None
    """Regex pattern for axes names and chunk indices in filenames.

    :meta public:

    """

    def __init__(
        self,
        files: str | os.PathLike[Any] | Sequence[str | os.PathLike[Any]],
        /,
        *,
        imread: Callable[..., NDArray[Any]] | type[LfdFile] | None = None,
        pattern: str | None = None,
        container: str | os.PathLike[Any] | None = None,
        sort: Callable[..., Any] | bool | None = None,
    ) -> None:
        if pattern is None:
            pattern = self._indexpattern
        if imread is None:
            imread = self._readfunction
        if imread is None:
            msg = 'imread function not specified'
            raise ValueError(msg)
        # convert PathLike to str so FileSequence applies glob expansion
        if isinstance(files, os.PathLike):
            files = os.fspath(files)

        imread_func: Callable[..., NDArray[Any]]

        if isinstance(imread, type) and issubclass(imread, LfdFile):

            def imread_func(
                filename: str | os.PathLike[Any],
                /,
                lfdfile: type[LfdFile] = imread,
                **kwargs: Any,
            ) -> NDArray[Any]:
                with lfdfile(filename) as lfdf:
                    return lfdf.asarray(**kwargs)

        else:
            imread_func = imread  # type: ignore[assignment]
        super().__init__(
            imread_func, files, container=container, sort=sort, pattern=pattern
        )


class RawPal(LfdFile):
    """Raw color palette.

    PAL files contain a single RGB or RGBA color palette, stored as 256x3
    or 256x4 unsigned bytes in C or Fortran order, without any header.

    Parameters:
        filename:
            Name of file to open.

    Examples:
        >>> with RawPal(DATA / 'rgb.pal') as f:
        ...     print(f.asarray()[100])
        ...
        [ 16 255 239]

    """

    _filepattern = r'.*\.(pal|raw|bin|lut)$'
    _figureargs: ClassVar[dict[str, Any]] = {'figsize': (6, 1)}

    @override
    def _init(self, **kwargs: Any) -> None:
        """Verify file size is 768 or 1024."""
        if self._filesize not in {768, 1024}:
            raise LfdFileError(self)
        self.shape = 256, -1
        self.dtype = numpy.dtype(numpy.uint8)
        self.axes = 'XS'

    @override
    def asarray(
        self, *, order: Literal['C', 'F'] | None = None, **kwargs: Any
    ) -> NDArray[numpy.uint8]:
        """Return palette data as uint8 array of shape (256, 3 or 4).

        Parameters:
            order:
                Data is stored in C (row-major) or Fortran (column-major)
                order.
                By default, the order is determined based on size
                and sum of differences.

        """
        self._seek()
        return self._asarray(order=order, **kwargs)

    @override
    def _asarray(
        self, *, order: Literal['C', 'F'] | None = None, **kwargs: Any
    ) -> NDArray[numpy.uint8]:
        """Return palette data as uint8 array of shape (256, 3 or 4)."""
        assert self._fh is not None
        data = numpy.fromfile(self._fh, numpy.uint8).reshape((256, -1))
        if order is None:
            a = data.astype(numpy.int32)
            b = a.reshape((-1, 256)).T
            if numpy.sum(numpy.abs(numpy.diff(a, axis=0))) > numpy.sum(
                numpy.abs(numpy.diff(b, axis=0))
            ):
                data = data.reshape((-1, 256)).T
        elif order == 'F':
            data = data.reshape((-1, 256)).T
        elif order != 'C':
            msg = f'unknown {order=!r}'  # type: ignore[unreachable]
            raise ValueError(msg)
        if data.shape[1] == 4 and numpy.all(data[:, 3] == 0):
            data[:, 3] = 255  # fix transparency
        return data

    @override
    def _plot(self, figure: Figure, /, **kwargs: Any) -> None:
        """Display palette stored in file."""
        pal = self.asarray().reshape((1, 256, -1))
        ax = figure.add_subplot(1, 1, 1)
        ax.set_title(self._filename)
        ax.yaxis.set_visible(False)
        ax.imshow(pal, aspect=20, origin='lower', interpolation='nearest')

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write palette to TIFF file."""
        kwargs.update(photometric='rgb', planarconfig='contig')
        kwargs2 = parse_kwargs(kwargs, 'order')
        data = self.asarray(**kwargs2)
        data = numpy.expand_dims(data, axis=0)
        tif.write(data, **kwargs)


class SimfcsVpl(LfdFile):
    """SimFCS or ImObj color palette.

    SimFCS VPL files contain a single RGB color palette, stored as 256x3
    unsigned bytes, preceded by a header. Files with a 22-byte header begin
    with the magic bytes ``b'vimage'`` and store the palette in Fortran order
    (3x256); files with a 24-byte header have no magic bytes and store the
    palette in C order (256x3).

    Parameters:
        filename:
            Name of file to open.

    Examples:
        >>> with SimfcsVpl(DATA / 'simfcs.vpl') as f:
        ...     data = f.asarray()
        ...     f.totiff(TEMP / '_simfcs.vpl.tif')
        ...     print(f.shape, data[100])
        ...
        (256, 3) [189 210 246]

    """

    _filepattern = r'.*\.vpl$'
    _figureargs: ClassVar[dict[str, Any]] = {'figsize': (6, 1)}

    name: str | None
    """Name of palette."""

    @override
    def _init(self, **kwargs: Any) -> None:
        """Verify file size and header."""
        assert self._fh is not None
        if self._filesize == 792:
            self._fh.seek(24)
            self.name = None
        elif self._filesize >= 790:
            if self._fh.read(7)[:6] != b'vimage':
                raise LfdFileError(self)
            self.name = bytes2str(self._fh.read(15))
        else:
            raise LfdFileError(self)
        self.shape = 256, 3
        self.dtype = numpy.dtype(numpy.uint8)
        self.axes = 'XS'

    @override
    def _asarray(self, **kwargs: Any) -> NDArray[numpy.uint8]:
        """Return palette data as uint8 array of shape (256, 3)."""
        assert self._fh is not None
        data = numpy.fromfile(self._fh, numpy.uint8, 768)
        if self._filesize == 792:
            return data.reshape((256, 3))
        return data.reshape((3, 256)).T

    @override
    def _plot(self, figure: Figure, /, **kwargs: Any) -> None:
        """Display palette stored in file."""
        pal = self.asarray().reshape((1, 256, -1))
        ax = figure.add_subplot(1, 1, 1)
        ax.set_title(self.name or self._filename)
        ax.yaxis.set_visible(False)
        ax.imshow(pal, aspect=20, origin='lower', interpolation='nearest')

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write palette to TIFF file."""
        kwargs.update(
            photometric='rgb', planarconfig='contig', description=self.name
        )
        data = numpy.expand_dims(self.asarray(), axis=0)
        tif.write(data, **kwargs)

    @override
    def _str(self) -> str | None:
        """Return name of palette."""
        if self.name:
            return f'name: {self.name}'
        return None


class SimfcsVpp(LfdFile):
    """SimFCS color palettes.

    SimFCS VPP files contain multiple BGRA color palettes, each stored as
    256x4 values of unsigned bytes preceded by a 24-byte Pascal string.

    Parameters:
        filename:
            Name of file to open.

    Examples:
        >>> with SimfcsVpp(DATA / 'simfcs.vpp') as f:
        ...     data = f.asarray('nice.vpl')
        ...     f.totiff(TEMP / '_simfcs.vpp.tif')
        ...     print(f.shape, data[100])
        ...
        (256, 4) [ 16 255 239 255]

    """

    _filepattern = r'.*\.vpp$'
    _filesizemin = 24

    names: list[str]
    """Names of palettes in file."""

    @override
    def _init(self, **kwargs: Any) -> None:
        """Read list of palette names from file."""
        assert self._fh is not None
        self.names = []
        while True:
            try:
                # read Pascal string
                strlen = ord(self._fh.read(1))
                name = bytes2str(self._fh.read(23)[:strlen].lower())
            except Exception as exc:
                raise LfdFileError(self) from exc
            if not name.endswith('.vpl'):
                break
            self.names.append(name)
            self._fh.seek(1024, 1)
        if not self.names:
            raise LfdFileError(self)
        self.shape = 256, 4
        self.dtype = numpy.dtype(numpy.uint8)
        self.axes = 'XS'
        self._figureargs = {'figsize': (6, len(self.names) / 6)}  # type: ignore[misc]

    @override
    def asarray(
        self, key: str | int = 0, *, rgba: bool = True, **kwargs: Any
    ) -> NDArray[numpy.uint8]:
        """Return palette data uint8 array of shape (256, 4).

        Parameters:
            key:
                Index or name of palette to return.
            rgba:
                Return RGBA palette instead of BGRA.

        """
        self._seek()
        return self._asarray(key=key, rgba=rgba, **kwargs)

    @override
    def _asarray(
        self, key: str | int = 0, *, rgba: bool = True, **kwargs: Any
    ) -> NDArray[numpy.uint8]:
        """Return palette data uint8 array of shape (256, 4)."""
        assert self._fh is not None
        if isinstance(key, int | numpy.integer):
            self.names[int(key)]
        else:
            key = self.names.index(key)
        self._fh.seek(key * 1048 + 24)
        data = numpy.fromfile(self._fh, numpy.uint8, 1024).reshape((256, 4))
        if rgba:
            data[:, :3] = data[:, 2::-1]
        if numpy.all(data[:, 3] == 0):
            data[:, 3] = 255  # fix transparency
        return data

    @override
    def _plot(self, figure: Figure, /, **kwargs: Any) -> None:
        """Display all palettes stored in file."""
        figure.subplots_adjust(top=0.96, bottom=0.02, left=0.18, right=0.95)
        for i, name in enumerate(self.names):
            a = self.asarray(i)
            a = a.reshape((1, 256, 4))
            ax = figure.add_subplot(len(self), 1, i + 1)
            if i == 0:
                ax.set_title(self._filename)
            ax.set_axis_off()
            ax.imshow(
                a, aspect='auto', origin='lower', interpolation='nearest'
            )
            pos = list(ax.get_position().bounds)
            figure.text(
                pos[0] - 0.01,
                pos[1],
                name[:-4],
                fontsize=10,
                horizontalalignment='right',
            )

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write all palettes to TIFF file."""
        kwargs.update(
            photometric='rgb',
            planarconfig='contig',
            contiguous=False,
            metadata=None,
        )
        for i, name in enumerate(self.names):
            data = self.asarray(key=i)
            data = numpy.expand_dims(data, axis=0)
            kwargs['description'] = name
            tif.write(data, **kwargs)

    @override
    def _str(self) -> str | None:
        """Return names of all palettes in file."""
        return indent('names:', *self.names)

    def __len__(self) -> int:
        return len(self.names)


class SimfcsJrn(LfdFile):
    r"""SimFCS journal.

    SimFCS JRN files contain metadata for several measurements, stored as
    key, value pairs in an unstructured ASCII format. Records usually start
    with lines of 80 ``'*'`` characters. The files do not contain array data.

    The metadata can be accessed as a list of dictionaries.

    Parameters:
        lower:
            Convert keys to lower case.

    Examples:
        >>> with SimfcsJrn(DATA / 'simfcs.jrn', lower=True) as f:
        ...     f[1]['paramters for tracking']['samplimg frequency']  # typo
        ...
        15625

    """

    _filemode = 'r'
    _fileencoding = 'cp1252'
    _filepattern = r'.*\.jrn$'
    _noplot = True

    # regular expressions of all keys found in journal files
    # note: many typos
    _keys_ = r"""
        Image experiment
        Correlation expt
        Card type
        Channel for tracking
        Up down flag
        DATE
        TIME
        Dark \d+
        Movement type
        Mode
        DC threshold
        EWmission
        Emission
        Extension
        Frames integrated
        Frequency domain
        Int scale factor\d+
        Linescan point\s*\d+
        Maximum cycles
        Points per orbit
        Sampli[mn]g frequency
        R harmonics
        R%
        Mod for auto R
        Points per pixel
        Radius
        Dwell time
        Period
        Rperiods
        Sampling freq
        Scan type
        Scanner t-constant
        Scanner time const
        Scanner voltage
        Scanning period
        Scanning radius
        Time/photon mode
        Number or r-periods
        Cycles per particle
        Voltage full scale
        DC threshold
        Z[_-]radius
        Z[_-]Period
        frame_[xy]_range
        wait_end_of_frame
        wait_end_of_line
        [xyz][0o]_frame
        [xyz]_Offset
        [xyz]_Position
        [xyz]_Range\d*
        [PM]\d_\d calibration factor for FLIMbox
        FLIM BOX data
        roi (?:serial|parrallel|parallel) (?:start|width|bin)
        clear cycles
        clearing mode
        amplifier gain
        on-chip multiplier gain
        pmode
        shutter open mode
        exposure time
        frame time
        total time
        frames written
        """

    _keys: re.Pattern[str] = re.compile(
        '({})'.format(
            '|'.join(
                i.strip().replace(' ', '[ ]')
                for i in _keys_.splitlines()
                if i.strip()
            )
        )
    )
    _skip = re.compile(r'\s*\(.*\)')  # ignore parenthesis in values

    _lower: bool
    _records: list[dict[str, str]]

    @override
    def __init__(
        self,
        filename: os.PathLike[Any] | str,
        /,
        *,
        lower: bool = False,
        _offset: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(filename, lower=lower, _offset=_offset, **kwargs)

    @override
    def _init(self, *, lower: bool = False, **kwargs: Any) -> None:
        """Read journal file and parse into list of dictionaries."""
        assert self._fh is not None
        firstline = self._fh.readline()
        if not firstline.startswith('*' * 80) or firstline.startswith('roi'):
            raise LfdFileError(self)
        content = self._fh.read()
        self._fsize = len(firstline) + len(content)
        if not firstline.startswith('***'):
            content = firstline + '\n' + content
        lower = bool(lower)
        self._lower = lower
        self._records = []
        for record in content.split('*' * 80):
            recdict = {}
            rec = record.split('COMMENTS', 1)
            if len(rec) > 1:
                rec, comments = rec
            else:
                rec, comments = rec[0], ''
            recdict['comments' if lower else 'COMMENTS'] = comments.strip(
                '* :;=\n\r\t'
            )
            rec = re.split(r'[*]{5}([\w\s]+)[*]{5}', rec)
            for item in zip(rec[1::2], rec[2::2], strict=True):
                key, value = item
                newdict: dict[str, Any] = {}
                key = key.strip('* :;=\n\r\t')
                if lower:
                    key = key.lower()
                value = self._parse_journal(
                    value, self._keys, newdict, lower=lower
                )
                recdict[key] = newdict
            self._parse_journal(record[0], self._keys, recdict, lower=lower)
            self._records.append(recdict)
        self.close()

    @override
    def _asarray(self, **kwargs: Any) -> NDArray[Any]:
        """Raise ValueError."""
        msg = 'SimfcsJrn file does not contain array data'
        raise ValueError(msg)

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image data to TIFF file."""
        msg = 'SimfcsJrn file does not contain image data'
        raise ValueError(msg)

    @staticmethod
    def _parse_journal(
        journal: str,
        repattern: re.Pattern[str],
        result: dict[str, Any] | None,
        *,
        lower: bool,
    ) -> dict[str, Any]:
        """Return dictionary of keys and values in journal string."""
        if result is None:
            result = {}
        keyval = re.split(repattern, journal, maxsplit=0)
        keyval = [s.strip('* :;=\n\r\t') for s in keyval]
        val = [astype(re.sub(SimfcsJrn._skip, '', v)) for v in keyval[2::2]]
        key = [k.lower() if lower else k for k in keyval[1:-1:2]]
        result.update(zip(key, val, strict=False))
        return result

    @override
    def _str(self) -> str | None:
        """Return string with information about file."""
        comments = 'comments' if self._lower else 'COMMENTS'
        return '\n'.join(
            indent(
                f'Record {i}',
                format_dict(record, prefix='', excludes=[comments, '_']),
                indent(comments, record[comments]),
            )
            for i, record in enumerate(self._records)
        )

    def __getitem__(self, key: int, /) -> dict[str, str]:
        """Return selected record."""
        return self._records[key]

    def __len__(self) -> int:
        """Return number of records."""
        return len(self._records)

    def __iter__(self) -> Iterator[dict[str, str]]:
        """Return iterator over records."""
        return iter(self._records)


class SimfcsBin(LfdFile):
    """SimFCS raw binary data.

    SimFCS BIN and RAW files contain homogeneous array data of any type and
    shape, stored C-contiguously in little-endian byte order.
    The files do not store shape, data type, or metadata. External knowledge
    is required to interpret the payload correctly. A common format is
    ``shape=(256, 256), dtype='uint16'``.

    Parameters:
        filename:
            Name of file to open.
        shape:
            Shape of array to read from file.
        dtype:
            Datatype of array in file.
        offset:
            Position in bytes of array data in file.
            Use to skip file header.
        validate_size:
            File size must exactly match offset, data shape and dtype.

    Examples:
        >>> with SimfcsBin(
        ...     DATA / 'simfcs.bin', shape=(-1, 256, 256), dtype='uint16'
        ... ) as f:
        ...     data = f.asarray(memmap=True)
        ...     f.totiff(TEMP / '_simfcs.bin.tif', compression='zlib')
        ...     print(f.shape, data[751, 127, 127])
        (752, 256, 256) 1

    """

    _filepattern = r'.*\.(bin|raw)$'
    _probe_priority = 100  # most generic format, try last

    @override
    def __init__(
        self,
        filename: os.PathLike[Any] | str,
        /,
        *,
        shape: tuple[int, ...] | None = None,
        dtype: DTypeLike | None = None,
        offset: int = 0,
        validate_size: bool = True,
        _offset: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            filename,
            shape=shape,
            dtype=dtype,
            offset=offset,
            validate_size=validate_size,
            _offset=_offset,
            **kwargs,
        )

    @override
    def _init(
        self,
        *,
        shape: tuple[int, ...] | None = None,
        dtype: DTypeLike | None = None,
        offset: int = 0,
        validate_size: bool = True,
        **kwargs: Any,
    ) -> None:
        """Validate file size is multiple of shape and dtype."""
        assert self._fh is not None
        if not 0 <= offset <= self._filesize:
            msg = 'offset out of range'
            raise LfdFileError(self, msg)
        shapes: list[tuple[int, ...]]
        dtypes: list[DTypeLike]
        if shape is None:
            shapes = [(256, 256), (-1, 256, 256), (128, 128), (64, 64)]
        else:
            shapes = [shape]
        dtypes = [numpy.uint16, numpy.uint8] if dtype is None else [dtype]
        for s, d in ((s, d) for s in shapes for d in dtypes):
            try:
                self.shape = determine_shape(
                    s, d, self._filesize - offset, validate=validate_size
                )
                break
            except Exception:  # noqa: S110
                pass
        else:
            msg = 'shape and dtype do not match file size'
            raise LfdFileError(self, msg)
        self.dtype = numpy.dtype(d)
        self._fh.seek(offset)

    @override
    def asarray(self, *, memmap: bool = False, **kwargs: Any) -> NDArray[Any]:
        """Return data as array of specified shape and type.

        Parameters:
            memmap:
                Return read-only memory-map to data array on disk.

        """
        self._seek()
        return self._asarray(memmap=memmap, **kwargs)

    @override
    def _asarray(self, *, memmap: bool = False, **kwargs: Any) -> NDArray[Any]:
        """Return data as array of specified shape and type."""
        assert self._fh is not None
        assert self.dtype is not None
        assert self.shape is not None
        dtype = '<' + self.dtype.char
        if memmap:
            return numpy.memmap(
                self._fh,
                dtype,
                mode='r',
                offset=0 if self._pos is None else self._pos,
                shape=self.shape,
            )
        data = numpy.fromfile(self._fh, dtype, count=product(self.shape))
        return data.reshape(self.shape)

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image data to TIFF file."""
        tif.write(self.asarray(), **kwargs)


SimfcsRaw = SimfcsBin


class SimfcsInt(LfdFile):
    """SimFCS intensity image.

    SimFCS INT files contain a single intensity image stored as 256x256
    values without any header. The data type is determined by file size:
    262144-byte files contain float32 data; 131072-byte files contain uint16
    data (older format). The measurement extension is usually encoded in the
    file name.

    Parameters:
        filename:
            Name of file to open.

    Examples:
        >>> with SimfcsInt(DATA / 'simfcs2036.int') as f:
        ...     print(f.asarray()[255, 255])
        ...
        3.0

    """

    _filepattern = r'.*\.(int|ac)$'

    @override
    def _init(self, **kwargs: Any) -> None:
        """Validate file size is 256 KB."""
        if self._filesize == 262144:
            self.dtype = numpy.dtype('<f4')
        elif self._filesize == 131072:
            self.dtype = numpy.dtype('<u2')
        else:
            msg = 'file size mismatch'
            raise LfdFileError(self, msg)
        self.shape = 256, 256
        self.axes = 'YX'

    @override
    def _asarray(self, **kwargs: Any) -> NDArray[numpy.uint16 | numpy.float32]:
        """Return data as 256x256 array of float32 or uint16."""
        assert self._fh is not None
        return numpy.fromfile(self._fh, self.dtype).reshape((256, 256))

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image data to TIFF file."""
        tif.write(self.asarray(), **kwargs)


class SimfcsIntPhsMod(LfdFile):
    """SimFCS lifetime component images.

    SimFCS INT, PHS and MOD files contain fluorescence lifetime image data
    from frequency-domain measurements.
    Three 256x256 float32 images are stored in separate files:
    intensity (``.int``), phase (``.phs``) and modulation (``.mod``).
    Phase values are in degrees, modulation in percent.
    The measurement extension and channel are often encoded in the file name.

    Parameters:
        filename:
            Name of file to open.

    Examples:
        >>> with SimfcsIntPhsMod(DATA / 'simfcs_1000.phs') as f:
        ...     print(f.asarray().mean((1, 2)))
        ...
        [5.717 0 0.04645]

    """

    _filepattern = r'.*\.(int|phs|mod)$'
    _figureargs: ClassVar[dict[str, Any]] = {'figsize': (6, 8)}

    @override
    def _init(self, **kwargs: Any) -> None:
        """Validate file size is 256 KB."""
        if self._filesize != 262144:
            msg = 'file size mismatch'
            raise LfdFileError(self, msg)
        self.dtype = numpy.dtype('<f4')
        self.shape = 256, 256
        self.axes = 'YX'

    @classmethod
    @override
    def _components(cls, filename: str, /) -> list[tuple[str, str]]:
        """Return possible names of component files."""
        return [(c, filename[:-3] + c) for c in ('int', 'phs', 'mod')]

    @override
    def _asarray(self, **kwargs: Any) -> NDArray[numpy.float32]:
        """Return image data as float32 array of shape (256, 256)."""
        assert self._fh is not None
        assert self.dtype is not None
        assert self.shape is not None
        return numpy.fromfile(self._fh, self.dtype).reshape(self.shape)

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image data to TIFF file."""
        update_kwargs(kwargs, contiguous=False, metadata=None)
        tif.write(self.asarray(), **kwargs)

    @override
    def _plot(self, figure: Figure, /, **kwargs: Any) -> None:
        """Display images stored in files."""
        assert pyplot is not None
        update_kwargs(kwargs, cmap='viridis')
        images = self.asarray()
        pyplot.subplots_adjust(bottom=0.03, top=0.97, hspace=0.1, wspace=0.1)
        axes = [
            pyplot.subplot2grid((3, 2), (0, 0), colspan=2, rowspan=2),
            pyplot.subplot2grid((3, 2), (2, 0)),
            pyplot.subplot2grid((3, 2), (2, 1)),
        ]
        for i, (img, ax, title) in enumerate(
            zip(
                images,
                axes,
                (self._filename + ' - int', 'phs', 'mod'),
                strict=True,
            )
        ):
            ax.set_title(title)
            if i == 0:
                ax.imshow(img, vmin=0, **kwargs)
            else:
                ax.set_axis_off()
                ax.imshow(img, **kwargs)


class SimfcsFit(LfdFile):
    """SimFCS fit data.

    SimFCS FIT files contain results from image scan analysis.
    The fit parameters are stored as a 1024x16 float64 array, followed by
    an 8-byte buffer and the intensity image used for the fit, stored as
    a 256x256 float32 array. The purpose of the 8-byte buffer is unknown.

    The 16 fit parameters are::

        W0
        Background
        Pixel size
        Triplet amplitude
        G1
        D1 (um2/s)
        G2
        D2 (um2/s)
        Exp aplitude  (actual spelling in file format)
        Exp time/Ch1 int
        Triplet rate/Ch2 int
        Fraction vesicle
        Radius vesicle
        Velocity modulus
        Velocity x
        Velocity y

    Parameters:
        filename:
            Name of file to open.

    Examples:
        >>> with SimfcsFit(DATA / 'simfcs.fit') as f:
        ...     dc_ref = f.asarray()
        ...     p_fit = f.p_fit(size=7)
        ...     f.totiff(TEMP / '_simfcs.fit.tif')
        ...     print(f'{p_fit[6, 1, 1]:.3f} {dc_ref[128, 128]:.2f}')
        ...
        0.937 20.23

    """

    _filepattern = r'.*\.fit$'

    # dtype of data in file
    _record_t = numpy.dtype(
        [
            ('p_fit', '<f8', (1024, 16)),
            ('_', '<f8'),
            ('dc_ref', '<f4', (256, 256)),
        ]
    )
    # 16 parameter labels
    _labels = (
        'W0',
        'Background',
        'Pixel size',
        'Triplet amplitude',
        'G1',
        'D1 (um2/s)',
        'G2',
        'D2 (um2/s)',
        'Exp aplitude',  # typo in SimFCS
        'Exp time/Ch1 int',
        'Triplet rate/Ch2 int',
        'Fraction vesicle',
        'Radius vesicle',
        'Velocity modulus',
        'Velocity x',
        'Velocity y',
    )

    @override
    def _init(self, **kwargs: Any) -> None:
        """Validate file size is 384 KB."""
        if self._filesize != 393224:
            msg = 'file size mismatch'
            raise LfdFileError(self, msg)

    @override
    def _asarray(self, **kwargs: Any) -> NDArray[numpy.float32]:
        """Return intensity image as NumPy array."""
        return self.dc_ref()

    def dc_ref(self) -> NDArray[numpy.float32]:
        """Return intensity image as NumPy array."""
        assert self._fh is not None
        self._fh.seek(131080)
        return numpy.fromfile(self._fh, '<f4', 65536).reshape((256, 256))

    def p_fit(self, size: int = 32) -> NDArray[numpy.float64]:
        """Return fit parameters as NumPy array.

        Parameters:
            size:
                Number of rows and columns of fit parameters array.

        """
        assert self._fh is not None
        if not 0 < size <= 32:
            msg = 'size out of range [1..32]'
            raise ValueError(msg)
        self._fh.seek(0)
        p_fit = numpy.fromfile(self._fh, '<f8', 16384).reshape((1024, 16))
        return p_fit[: size * size].reshape((size, size, 16))

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image and fit data to TIFF file."""
        update_kwargs(kwargs, contiguous=False, metadata=None)
        tif.write(self.dc_ref(), description='dc_ref', **kwargs)
        tif.write(self.p_fit(), description='p_fit', **kwargs)

    @override
    def _str(self) -> str | None:
        """Return additional information about file."""
        return 'dc_ref: (256, 256) float32\np_fit: (32, 32, 16) float64'


class SimfcsCyl(LfdFile):
    """SimFCS orbital tracking data.

    SimFCS CYL files contain intensity data from orbital tracking
    measurements, stored as a uint16 array of shape
    (2 channels, number of orbits, 256 points per orbit).

    The number of channels and points per orbit can be read from the
    associated journal file.

    Parameters:
        filename:
            Name of file to open.
        shape:
            Number of channels, orbits, and points per orbit.

    Examples:
        >>> with SimfcsCyl(DATA / 'simfcs.cyl') as f:
        ...     data = f.asarray()
        ...     f.totiff(TEMP / '_simfcs.cyl.tif')
        ...     print(f.shape, data[0, -1, :4])
        ...
        (2, 3291, 256) [109 104 105 112]

    """

    _filepattern = r'.*\.cyl$'
    _figureargs: ClassVar[dict[str, Any]] = {'figsize': (6, 3)}

    @override
    def __init__(
        self,
        filename: os.PathLike[Any] | str,
        /,
        *,
        shape: tuple[int, int, int] = (2, -1, 256),
        _offset: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(filename, shape=shape, _offset=_offset, **kwargs)

    @override
    def _init(
        self, *, shape: tuple[int, int, int] = (2, -1, 256), **kwargs: Any
    ) -> None:
        """Verify file size matches shape."""
        channels, orbits, points_per_orbit = shape
        if channels > 2 or channels < 1:
            msg = f'{channels=} out of range [1..2]'
            raise ValueError(msg)
        if points_per_orbit > 256 or points_per_orbit < 1:
            msg = f'{points_per_orbit=} out of range [1..256]'
            raise ValueError(msg)
        if orbits <= 0:
            frame_size = points_per_orbit * channels * 2
            if self._filesize % frame_size:
                msg = 'invalid shape'
                raise LfdFileError(self, msg)
            orbits = int(self._filesize // frame_size)
        elif self._filesize != points_per_orbit * orbits * channels * 2:
            msg = 'invalid shape'
            raise LfdFileError(self, msg)
        self.shape = channels, orbits, points_per_orbit
        self.dtype = numpy.dtype('<u2')

    @override
    def _asarray(self, **kwargs: Any) -> NDArray[numpy.uint16]:
        """Return data as (channels, -1, points_per_orbit) array of uint16."""
        assert self._fh is not None
        assert self.dtype is not None
        assert self.shape is not None
        return numpy.fromfile(self._fh, self.dtype).reshape(self.shape)

    @override
    def _plot(self, figure: Figure, /, **kwargs: Any) -> None:
        """Display images stored in file."""
        assert pyplot is not None
        update_kwargs(kwargs, cmap='viridis', vmin=0)
        pyplot.subplots_adjust(bottom=0.1, top=0.9, hspace=0.2, wspace=0.1)
        ch0, ch1 = self.asarray()[:2]
        ax = pyplot.subplot2grid((2, 1), (0, 0))
        ax.set_title(self._filename)
        ax.imshow(ch0.T, aspect='auto', **kwargs)
        ax.set_yticks([])  # 0, ch0.shape[1]])
        ax = pyplot.subplot2grid((2, 1), (1, 0), sharex=ax, sharey=ax)
        ax.imshow(ch1.T, aspect='auto', **kwargs)
        pyplot.setp(ax.get_xticklabels(), visible=False)

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image data to TIFF file."""
        update_kwargs(kwargs, contiguous=False, metadata=None)
        for data in self.asarray():
            tif.write(data, **kwargs)

    @override
    def _str(self) -> str | None:
        """Return additional information about file."""
        assert self.shape is not None
        return 'channels: {}\norbits: {}\npoints_per_orbit: {}'.format(
            *self.shape
        )


class SimfcsRef(LfdFile):
    """SimFCS referenced fluorescence lifetime images.

    SimFCS REF files contain referenced fluorescence lifetime image data.
    Five square float32 images are stored consecutively. The image size is
    not stored explicitly and must be inferred from the total file size.
    Common files contain 256x256 images:

    0. dc - intensity
    1. ph1 - phase of 1st harmonic
    2. md1 - modulation of 1st harmonic
    3. ph2 - phase of 2nd harmonic
    4. md2 - modulation of 2nd harmonic

    Phase values are in degrees, the modulation values are normalized.
    Phase and modulation values may be NaN.

    Parameters:
        filename:
            Name of file to open.

    Examples:
        >>> with SimfcsRef(DATA / 'simfcs.ref') as f:
        ...     data = f.asarray()
        ...     f.totiff(TEMP / '_simfcs.ref.tif')
        ...     print(f.shape, data[:, 255, 255])
        ...
        (5, 256, 256) [301.3 44.71 0.6185 68.13 0.3174]

    """

    _filepattern = r'.*\.ref$'
    _figureargs: ClassVar[dict[str, Any]] = {'figsize': (6, 11)}

    @override
    def _init(self, **kwargs: Any) -> None:
        """Verify file size is as expected."""
        if self._filesize > 4294967295:
            raise LfdFileError(self)
        if self._filesize % 20 != 0:
            raise LfdFileError(self)
        size = math.sqrt(self._filesize // 20)
        if not size.is_integer():
            raise LfdFileError(self)
        self.shape = 5, int(size), int(size)
        self.dtype = numpy.dtype('<f4')
        self.axes = 'SYX'

    @override
    def _asarray(self, **kwargs: Any) -> NDArray[numpy.float32]:
        """Return images as float32 array of shape (-1, 256, 256)."""
        assert self._fh is not None
        assert self.dtype is not None
        assert self.shape is not None
        return numpy.fromfile(self._fh, self.dtype).reshape(self.shape)

    @override
    def _plot(self, figure: Figure, /, **kwargs: Any) -> None:
        """Display images stored in file."""
        assert pyplot is not None
        update_kwargs(kwargs, cmap='viridis')
        images = self.asarray()
        pyplot.subplots_adjust(bottom=0.02, top=0.97, hspace=0.1, wspace=0.1)
        axes = [
            pyplot.subplot2grid((4, 2), (0, 0), colspan=2, rowspan=2),
            pyplot.subplot2grid((4, 2), (2, 0)),
            pyplot.subplot2grid((4, 2), (2, 1)),
            pyplot.subplot2grid((4, 2), (3, 0)),
            pyplot.subplot2grid((4, 2), (3, 1)),
        ]
        for i, (img, ax, title) in enumerate(
            zip(
                images,
                axes,
                (self._filename, 'ph1', 'md1', 'ph2', 'md2'),
                strict=True,
            )
        ):
            ax.set_title(title)
            if i == 0:
                ax.imshow(img, vmin=0, **kwargs)
            else:
                ax.set_axis_off()
                ax.imshow(img, **kwargs)

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image data to TIFF file."""
        update_kwargs(kwargs, contiguous=True)
        for image, label in zip(
            self.asarray(), ('dc', 'ph1', 'md1', 'ph2', 'md2'), strict=True
        ):
            tif.write(image, description=label, **kwargs)


class SimfcsBh(LfdFile):
    """SimFCS Becker and Hickl fluorescence lifetime histogram.

    SimFCS B&H files contain time-domain fluorescence lifetime histogram data,
    acquired from Becker and Hickl(r) TCSPC cards, or converted from other
    data sources.
    The data are stored consecutively as 256 bins of 256x256 float32 images.
    B&H files are occasionally used to store consecutive 256x256 float32
    images, for example, volume data.

    Parameters:
        filename:
            Name of file to open.

    Examples:
        >>> with SimfcsBh(DATA / 'simfcs.b&h') as f:
        ...     data = f.asarray()
        ...     f.totiff(TEMP / '_simfcs.b&h.tif')
        ...     print(f.shape, data[59, 1, 84])
        ...
        (256, 256, 256) 12.0

    """

    _filepattern = r'.*\.(b&h)$'

    @override
    def _init(self, **kwargs: Any) -> None:
        """Verify file size is multiple of 262144."""
        if self._filesize % 262144:
            raise LfdFileError(self)
        self.shape = int(self._filesize // 262144), 256, 256
        self.dtype = numpy.dtype('<f4')
        self.axes = 'QYX'

    @override
    def _asarray(self, **kwargs: Any) -> NDArray[numpy.float32]:
        """Return image as float32 array of shape (-1, 256, 256)."""
        assert self._fh is not None
        assert self.dtype is not None
        assert self.shape is not None
        return numpy.fromfile(self._fh, self.dtype).reshape(self.shape)

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image data to TIFF file."""
        update_kwargs(kwargs, compression='zlib', contiguous=False)
        data = self.asarray()
        # reshape according to axes provided by user
        axes = parse_kwargs(kwargs, axes=None)['axes']
        if axes:
            shape_axes = {
                'ZYX': (0, None, 1, 2),
                'TYX': (0, None, None, 1, 2),
            }[axes]
            shape = tuple(
                1 if i is None else data.shape[i] for i in shape_axes
            )
            data = data.reshape(shape)
        tif.write(data, **kwargs)


class SimfcsBhz(SimfcsBh):
    """SimFCS compressed Becker and Hickl fluorescence lifetime histogram.

    SimFCS BHZ files contain time-domain fluorescence lifetime histogram data,
    acquired from Becker and Hickl(r) TCSPC cards, or converted from other
    data sources.
    SimFCS BHZ files are ZIP archives containing a single B&H file. The inner
    file stores the same sequence of float32 images as described for
    :py:class:`SimfcsBh`.

    Examples:
        >>> with SimfcsBhz(DATA / 'simfcs.bhz') as f:
        ...     data = f.asarray()
        ...     f.totiff(TEMP / '_simfcs.bhz.tif')
        ...     print(f.shape, data[59, 1, 84])
        ...
        (256, 256, 256) 12.0

    """

    _filepattern = r'.*\.(bhz)$'

    _fh: IO[bytes]

    @override
    def _init(self, **kwargs: Any) -> None:
        """Verify Zip file contains file with size multiple of 262144."""
        with zipfile.ZipFile(self._fh) as zf:
            try:
                filesize = zf.filelist[0].file_size
            except (zipfile.BadZipfile, IndexError, AttributeError) as exc:
                raise LfdFileError(self) from exc
        if filesize % 262144:
            raise LfdFileError(self)
        self.shape = filesize // 262144, 256, 256
        self.dtype = numpy.dtype('<f4')
        self.axes = 'QYX'

    @override
    def _asarray(self, **kwargs: Any) -> NDArray[numpy.float32]:
        """Return image as float32 array of shape (256, 256, 256)."""
        assert self._fh is not None
        assert self.shape is not None
        with zipfile.ZipFile(self._fh) as zf:
            data = zf.read(zf.filelist[0])
        return numpy.frombuffer(data, self.dtype).reshape(self.shape).copy()


class SimfcsB64(LfdFile):
    """SimFCS integer intensity data.

    SimFCS B64 files contain one or more square intensity images, a carpet
    of lines, or a stream of intensity data.
    The first 4 bytes store the square image size as int32. The remaining
    payload stores contiguous int16 values.
    The measurement extension and 'carpet' identifier are usually encoded
    in the file name. The file contents are not fully self-describing: the
    same layout may represent one image, multiple square images, a carpet, or
    a 1D stream of intensity values.

    Parameters:
        filename:
            Name of file to open.
        dtype:
            Type of data in file.
        maxsize:
            Maximum square image length.

    Examples:
        >>> with SimfcsB64(DATA / 'simfcs.b64') as f:
        ...     data = f.asarray()
        ...     f.totiff(TEMP / '_simfcs.b64.tif', compression='zlib')
        ...     print(f.shape, data[101, 255, 255])
        ...
        (102, 256, 256) 0

    """

    _filepattern = r'.*\.b64$'

    @override
    def __init__(
        self,
        filename: os.PathLike[Any] | str,
        /,
        *,
        dtype: DTypeLike | None = '<i2',
        maxsize: int = 4096,
        _offset: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            filename, dtype=dtype, maxsize=maxsize, _offset=_offset, **kwargs
        )

    @override
    def _init(
        self,
        *,
        dtype: DTypeLike | None = '<i2',
        maxsize: int = 4096,
        **kwargs: Any,
    ) -> None:
        """Read file header."""
        assert self._fh is not None
        size = struct.unpack('<i', self._fh.read(4))[0]
        if not 1 <= size <= maxsize:
            msg = 'image size out of range'
            raise LfdFileError(self, msg)
        self.isize = size
        self.shape = size, size
        self.dtype = numpy.dtype(dtype)
        self.axes = 'YX'
        # determine number of images in file
        size = product(self.shape) * self.dtype.itemsize
        fsize = self._filesize - 4
        if fsize % self.dtype.itemsize:
            msg = 'file size mismatch'
            raise ValueError(msg)
        if 'carpet' in self._filename.lower():
            self.shape = (
                int((fsize // self.dtype.itemsize) // self.isize),
                self.isize,
            )
        elif fsize % size:
            # data stream or carpet
            self.shape = (int(fsize // self.dtype.itemsize),)
            self.axes = 'X'
        elif fsize // size > 1:
            # multiple images
            self.shape = (int(fsize // size), *self.shape)
            self.axes = 'IYX'

    @override
    def _asarray(self, **kwargs: Any) -> NDArray[numpy.int16]:
        """Return intensity data as 1D, 2D, or 3D array of int16."""
        assert self._fh is not None
        assert self.dtype is not None
        assert self.shape is not None
        count = product(self.shape)
        data = numpy.fromfile(self._fh, '<' + self.dtype.char, count=count)
        return data.reshape(self.shape)

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image data to TIFF file."""
        tif.write(self.asarray(), **kwargs)


def simfcsb64_write(
    filename: os.PathLike[Any] | str,
    data: ArrayLike,
    /,
) -> None:
    """Write array of square int16 images to B64 file.

    Refer to :py:class:`SimfcsB64` for the B64 file format.

    Parameters:
        filename:
            Name of file to write.
        data:
            Data to write to file.
            Must be of shape (-1, size, size) and type int16.

    Examples:
        >>> data = (
        ...     numpy.arange(5 * 256 * 256)
        ...     .reshape((5, 256, 256))
        ...     .astype('int16')
        ... )
        >>> simfcsb64_write(TEMP / '_test.b64', data)
        >>> with SimfcsB64(TEMP / '_test.b64') as f:
        ...     assert numpy.array_equal(f.asarray(), data)
        ...

    """
    data = numpy.asarray(data)
    if data.dtype.char != 'h':
        msg = f'invalid {data.dtype=!r} != int16'
        raise ValueError(msg)
    # TODO: write carpet
    if data.ndim != 3 or data.shape[1] != data.shape[2]:
        msg = f'invalid {data.shape=!r} != (-1, size, size)'
        raise ValueError(msg)
    with open(filename, 'wb') as fh:
        fh.write(struct.pack('<i', data.shape[-1]))
        data.tofile(fh)


class SimfcsI64(LfdFile):
    """SimFCS compressed intensity image.

    SimFCS I64 files contain a single square intensity image, stored as a
    Zlib deflate compressed stream of one int32 (defining the image size in
    x and y dimensions) and the float32 image data.
    The measurement extension is usually encoded in the file name.
    Some files with an ``.i64`` extension contain multiple images instead of a
    single image.

    Parameters:
        filename:
            Name of file to open.
        dtype:
            Type of data in file.
        maxsize:
            Maximum square image length.

    Examples:
        >>> with SimfcsI64(DATA / 'simfcs1000.i64') as f:
        ...     data = f.asarray()
        ...     f.totiff(TEMP / '_simfcs1000.i64.tif')
        ...     print(f.shape, data[128, 128])
        ...
        (256, 256) 12.3125

    """

    _filepattern = r'.*\.i64$'

    @override
    def __init__(
        self,
        filename: os.PathLike[Any] | str,
        /,
        *,
        dtype: DTypeLike | None = '<f4',
        maxsize: int = 1024,
        _offset: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            filename, dtype=dtype, maxsize=maxsize, _offset=_offset, **kwargs
        )

    @override
    def _init(
        self,
        *,
        dtype: DTypeLike | None = '<f4',
        maxsize: int = 1024,
        **kwargs: Any,
    ) -> None:
        """Read file header."""
        if not 32 <= self._filesize <= 67108864:  # limit to 64 MB
            msg = 'file size out of range'
            raise LfdFileError(self, msg)
        size = struct.unpack('<i', self._decompress_header(4))[0]
        if not 2 <= size <= maxsize:
            msg = 'image size out of range'
            raise LfdFileError(self, msg)
        self.shape = size, size
        self.dtype = numpy.dtype(dtype)
        self.axes = 'YX'

    @override
    def _asarray(self, **kwargs: Any) -> NDArray[numpy.float32]:
        """Return data as 2D array of float32."""
        assert self._fh is not None
        assert self.shape is not None
        assert self.dtype is not None
        bufsize = product(self.shape) * self.dtype.itemsize + 4
        rawdata = zlib.decompress(self._fh.read(), 15, bufsize)
        data = numpy.frombuffer(rawdata, self.dtype, offset=4)
        data = data.copy()  # make writable
        try:
            data = data.reshape((self.shape[0], self.shape[1]))
        except Exception:
            # Z64 format with I64 extension
            data = data.reshape((-1, self.shape[0], self.shape[1]))
        return data

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image data to TIFF file."""
        tif.write(self.asarray(), **kwargs)


def simfcsi64_write(
    filename: os.PathLike[Any] | str,
    data: ArrayLike,
    /,
) -> None:
    """Write a single float32 image to I64 file.

    Refer to :py:class:`SimfcsI64` for the I64 file format.

    Parameters:
        filename:
            Name of file to write.
        data:
            Data to write.
            Must be of shape (size, size) and type float32.

    Examples:
        >>> data = numpy.arange(256 * 256).reshape((256, 256)).astype('f4')
        >>> simfcsi64_write(TEMP / '_test.i64', data)
        >>> with SimfcsI64(TEMP / '_test.i64') as f:
        ...     assert numpy.array_equal(f.asarray(), data)
        ...

    """
    data = numpy.asarray(data)
    if data.dtype.char != 'f':
        msg = f'{data.dtype=!r} != float32'
        raise ValueError(msg)
    if data.ndim != 2 or data.shape[0] != data.shape[1]:
        msg = f'{data.shape=!r} != (size, size)'
        raise ValueError(msg)
    rawdata = struct.pack('<I', data.shape[0]) + data.tobytes()
    rawdata = zlib.compress(rawdata)
    with open(filename, 'wb') as fh:
        fh.write(rawdata)


class SimfcsZ64(LfdFile):
    """SimFCS compressed image stack.

    SimFCS Z64 files contain stacks of square images such as intensity volumes
    or time-domain fluorescence lifetime histograms acquired from
    Becker and Hickl(r) TCSPC cards.
    The data are stored as a Zlib deflate compressed stream of two int32
    values, defining the image size and number of images, followed by float32
    image data.
    Some legacy files, especially names containing 'allDC', contain a
    duplicated header or report an incorrect image count.

    Parameters:
        filename:
            Name of file to open.
        dtype:
            Data type of image array.
        maxsize:
            Maximum square image length and number of images.
        doubleheader:
            File contains two copies of header.

    Examples:
        >>> with SimfcsZ64(DATA / 'simfcs.z64') as f:
        ...     data = f.asarray()
        ...     f.totiff(TEMP / '_simfcs.z64.tif')
        ...     print(f.shape, data[142, 128, 128])
        ...
        (256, 256, 256) 2.0

    """

    _filepattern = r'.*\.(z64|i64)$'
    _filesizemin = 32

    @override
    def __init__(
        self,
        filename: os.PathLike[Any] | str,
        /,
        *,
        dtype: DTypeLike | None = '<f4',
        maxsize: tuple[int, int] = (256, 1024),
        doubleheader: bool = False,
        _offset: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            filename,
            dtype=dtype,
            maxsize=maxsize,
            doubleheader=doubleheader,
            _offset=_offset,
            **kwargs,
        )

    @override
    def _init(
        self,
        *,
        dtype: DTypeLike | None = '<f4',
        maxsize: tuple[int, int] = (256, 1024),
        doubleheader: bool = False,
        **kwargs: Any,
    ) -> None:
        """Read file header."""
        self._skip = 8 if doubleheader else 0
        header = self._decompress_header(self._skip + 8)
        size, inum = struct.unpack_from('<ii', header, self._skip)[:2]
        if not 2 <= size <= maxsize[-1] or not 2 <= inum <= maxsize[0]:
            msg = 'image size out of range'
            raise LfdFileError(self, msg)
        if inum == 1 or (doubleheader and 'allDC' in self._filename):
            self.shape = size, size
            self.axes = 'YX'
        else:
            self.shape = inum, size, size
            self.axes = 'QYX'
        self.dtype = numpy.dtype(dtype)

    @override
    def _asarray(self, **kwargs: Any) -> NDArray[numpy.float32]:
        """Return data as 3D array of float32."""
        assert self._fh is not None
        assert self.shape is not None
        assert self.dtype is not None
        bufsize = product(self.shape) * self.dtype.itemsize + 16
        rawdata = zlib.decompress(self._fh.read(), 15, bufsize)
        try:
            data = numpy.frombuffer(
                rawdata, '<' + self.dtype.char, offset=self._skip + 8
            )
            data = data.copy()  # make writable
            return data.reshape(self.shape)
        except ValueError:
            return data[2:].reshape(self.shape[1:])

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image data to TIFF file."""
        update_kwargs(kwargs, compression='zlib', contiguous=False)
        data = self.asarray()
        # reshape according to axes provided by user
        axes = parse_kwargs(kwargs, axes=None)['axes']
        if axes:
            shape_axes = {
                'ZYX': (0, None, 1, 2),
                'TYX': (0, None, None, 1, 2),
            }[axes]
            shape = tuple(
                1 if i is None else data.shape[i] for i in shape_axes
            )
            data = data.reshape(shape)
        tif.write(data, **kwargs)


def simfcsz64_write(
    filename: os.PathLike[Any] | str,
    data: ArrayLike,
    /,
) -> None:
    """Write stack of float32 images to Z64 file.

    Refer to :py:class:`SimfcsZ64` for the Z64 file format.

    Parameters:
        filename:
            Name of file to write.
        data:
            Data to write.
            Must be of shape (-1, size, size) and type float32.

    Examples:
        >>> data = (
        ...     numpy.arange(5 * 256 * 256).reshape((5, 256, 256)).astype('f4')
        ... )
        >>> simfcsz64_write(TEMP / '_test.z64', data)
        >>> with SimfcsZ64(TEMP / '_test.z64') as f:
        ...     assert numpy.array_equal(f.asarray(), data)
        ...

    """
    data = numpy.asarray(data)
    if data.dtype.char != 'f':
        msg = f'{data.dtype=!r} != float32'
        raise ValueError(msg)
    if data.ndim != 3 or data.shape[1] != data.shape[2]:
        msg = f'{data.shape=!r} != (-1, size, size)'
        raise ValueError(msg)
    rawdata = struct.pack('<II', data.shape[2], data.shape[0]) + data.tobytes()
    rawdata = zlib.compress(rawdata)
    with open(filename, 'wb') as fh:
        fh.write(rawdata)


class SimfcsR64(SimfcsRef):
    """SimFCS compressed referenced fluorescence lifetime images.

    SimFCS R64 files contain referenced fluorescence lifetime images.
    The data are stored as a Zlib deflate compressed stream of one int32
    (defining the image size in x and y dimensions) and five (or more)
    square float32 images:

    0. dc - intensity
    1. ph1 - phase of 1st harmonic
    2. md1 - modulation of 1st harmonic
    3. ph2 - phase of 2nd harmonic
    4. md2 - modulation of 2nd harmonic

    Phase values are in degrees, the modulation values are normalized.
    Phase and modulation values may be ``NaN``.

    Parameters:
        dtype:
            Data type of image array.
        maxsize:
            Maximum square length of image array.

    Examples:
        >>> with SimfcsR64(DATA / 'simfcs.r64') as f:
        ...     data = f.asarray()
        ...     f.totiff(TEMP / '_simfcs.r64.tif')
        ...     print(f.shape, data[:, 100, 200])
        ...
        (5, 256, 256) [0.25 23.22 0.642 104.3 2.117]

    """

    _filepattern = r'.*\.r64$'

    @override
    def __init__(
        self,
        filename: os.PathLike[Any] | str,
        /,
        *,
        dtype: DTypeLike | None = '<f4',
        maxsize: int = 1024,
        _offset: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            filename, dtype=dtype, maxsize=maxsize, _offset=_offset, **kwargs
        )

    @override
    def _init(
        self,
        *,
        dtype: DTypeLike | None = '<f4',
        maxsize: int = 1024,
        **kwargs: Any,
    ) -> None:
        """Read file header."""
        if self._filesize < 32:
            msg = 'file size out of range'
            raise LfdFileError(self, msg)
        size = struct.unpack('<i', self._decompress_header(4))[0]
        if not 2 <= size <= maxsize:
            msg = 'image size out of range'
            raise LfdFileError(self, msg)
        # can't determine real shape without decompressing whole file
        self.shape = 5, size, size
        self.dtype = numpy.dtype(dtype)
        self.axes = 'SYX'

    @override
    def _asarray(self, **kwargs: Any) -> NDArray[numpy.float32]:
        """Return data as 3D array of float32."""
        assert self._fh is not None
        assert self.shape is not None
        assert self.dtype is not None
        bufsize = product(self.shape) * self.dtype.itemsize + 4
        rawdata = zlib.decompress(self._fh.read(), bufsize=bufsize)
        data = numpy.frombuffer(rawdata, '<' + self.dtype.char, offset=4)
        data = data[: product(self.shape)].copy()  # make writable
        return data.reshape((-1, self.shape[1], self.shape[2]))

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image data to TIFF file."""
        update_kwargs(
            kwargs, compression='zlib', contiguous=False, metadata=False
        )
        label = 'dc'
        for i, image in enumerate(self.asarray()):
            if i > 0:
                label = f'ph{(i + 1) // 2}' if i % 2 else f'md{i // 2}'
            tif.write(image, description=label, **kwargs)


def simfcsr64_write(
    filename: os.PathLike[Any] | str,
    data: ArrayLike,
    /,
) -> None:
    """Write referenced data to R64 file.

    Refer to :py:class:`SimfcsR64` for the format of referenced data.

    Parameters:
        filename:
            Name of file to write.
        data:
            Referenced data to write.
            Must be of shape (5, size, size) and type float32.

    Examples:
        >>> data = (
        ...     numpy.arange(5 * 256 * 256).reshape((5, 256, 256)).astype('f4')
        ... )
        >>> simfcsr64_write(TEMP / '_test.r64', data)
        >>> with SimfcsR64(TEMP / '_test.r64') as f:
        ...     assert numpy.array_equal(f.asarray(), data)
        ...

    """
    data = numpy.asarray(data)
    if data.dtype.char != 'f':
        msg = f'{data.dtype=!r} != float32'
        raise ValueError(msg)
    if data.ndim != 3 or data.shape[0] < 5 or data.shape[1] != data.shape[2]:
        msg = f'invalid {data.shape=!r}'
        raise ValueError(msg)
    rawdata = struct.pack('<I', data.shape[-1]) + data.tobytes()
    rawdata = zlib.compress(rawdata)
    with open(filename, 'wb') as fh:
        fh.write(rawdata)


class SimfcsGpSeries(LfdFileSequence):
    """SimFCS generalized polarization image series.

    SimFCS GP series contain intensity images from two channels, stored in
    separate :py:class:`SimfcsInt` files with consecutive names.

    Examples:
        >>> ims = SimfcsGpSeries(DATA / 'gpint/v*.int')
        >>> ims.axes
        'CI'
        >>> ims = ims.asarray()
        >>> ims.shape
        (2, 135, 256, 256)

    """

    _readfunction = SimfcsInt
    _indexpattern = r'(?P<C>\d)(?P<I>\d+)\.int'


class GlobalsLif(LfdFile):
    """Globals binary lifetime data.

    Globals LIF files contain array and meta data of multiple frequency-domain
    cuvette lifetime measurement, stored as consecutive 472-byte records.
    The number of frequencies per record is limited to 25. The format was
    also used by ISS software.

    Parameters:
        filename:
            Name of file to open.

    Examples:
        >>> with GlobalsLif(DATA / 'globals.lif') as f:
        ...     print(len(f), f[42]['date'], f[42].asarray().shape)
        ...
        43 1987.8.8 (5, 11)

    """

    _filepattern = r'.*\.lif$'

    _records: list[Record]
    _record_t = numpy.dtype(
        [
            ('_title_len', 'u1'),
            ('title', 'S80'),
            ('number', 'i2'),
            ('frequency', [('_len', 'u1'), ('str', 'S6')], 25),
            ('phase', 'i2', 25),
            ('modulation', 'i2', 25),
            ('deltap', 'i2', 25),
            ('deltam', 'i2', 25),
            ('nanal', 'i2'),
            ('date', 'i2', 3),
            ('time', 'i2', 3),
        ]
    )

    class Record(dict[str, object]):
        """Record in GlobalsLif files."""

        def asarray(self) -> NDArray[Any]:
            """Return record array data."""
            return numpy.array(
                (
                    self['frequency'],
                    self['phase'],
                    self['modulation'],
                    self['deltap'],
                    self['deltam'],
                )
            )

        @override
        def __str__(self) -> str:
            return format_dict(self)

    @override
    def _init(self, **kwargs: Any) -> None:
        """Verify file size and read all records."""
        assert self._fh is not None
        if self._filesize % 472 or self._filesize // 472 > 1024:
            raise LfdFileError(self)
        records = []
        for rec in numpy.rec.fromfile(self._fh, self._record_t):
            number = int(rec['number'])
            if number == 0:
                continue
            if number > 25:
                warnings.warn('corrupted record', stacklevel=2)
                continue
            record = self.Record()
            record['number'] = number
            record['title'] = bytes2str(rec['title'][: rec['_title_len']])
            record['nanal'] = int(rec['nanal'])
            record['date'] = '{}.{}.{}'.format(*rec['date'])
            record['time'] = '{}:{}:{}'.format(*rec['time'])
            record['frequency'] = numpy.array(
                [float(f[:i].strip()) for i, f in rec['frequency'][:number]],
                dtype=numpy.float64,
            )
            record['phase'] = rec['phase'][:number] / 100.0
            record['modulation'] = rec['modulation'][:number] / 100.0
            record['deltap'] = rec['deltap'][:number] / 100.0
            record['deltam'] = rec['deltam'][:number] / 100.0
            records.append(record)
        self._records = records

    @override
    def asarray(
        self,
        key: int = 0,
        **kwargs: Any,
    ) -> NDArray[numpy.float64]:
        """Return freq, phi, mod, dp, dm of selected record as NumPy array."""
        self._seek()
        return self._asarray(key=key, **kwargs)

    @override
    def _asarray(
        self,
        key: int = 0,
        **kwargs: Any,
    ) -> NDArray[numpy.float64]:
        """Return freq, phi, mod, dp, dm of selected record as NumPy array."""
        if self._records:
            return self._records[key].asarray()
        return numpy.empty((5, 0), numpy.float64)

    @override
    def _plot(self, figure: Figure, /, **kwargs: Any) -> None:
        """Plot all phase and modulation vs log of frequency."""
        assert pyplot is not None
        assert cycler is not None
        maxplots = 50
        colors: list[str] = []
        for c in (
            '#1f77b4',
            '#ff7f0e',
            '#2ca02c',
            '#d62728',
            '#9467bd',
            '#8c564b',
            '#e377c2',
            '#7f7f7f',
            '#bcbd22',
            '#17becf',
        ):
            colors.extend((c, c))
        colors = cycler.cycler(color=colors)
        pyplot.subplots_adjust(bottom=0.12)
        # phase and modulation
        ax = pyplot.subplot2grid((3, 1), (0, 0), colspan=2, rowspan=2)
        ax.set_title(self._filename)
        ax.set_ylabel('Phase (\xb0) and Modulation (%)')
        ax.set_prop_cycle(colors)
        for rec in self._records[:maxplots]:
            ax.semilogx(rec['frequency'], rec['phase'], '+-')
            ax.semilogx(rec['frequency'], rec['modulation'], '.-')
        # delta
        ax = pyplot.subplot2grid((3, 1), (2, 0), sharex=ax)
        ax.set_ylabel('Delta Phase and Modulation')
        ax.set_xlabel('Frequency (MHz)')
        ax.set_prop_cycle(colors)
        for rec in self._records[:maxplots]:
            ax.semilogx(rec['frequency'], rec['deltap'], '+-')
            ax.semilogx(rec['frequency'], rec['deltam'], '.-')

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image data to TIFF file."""
        msg = 'GlobalsLif file does not contain image data'
        raise ValueError(msg)

    @override
    def _str(self) -> str | None:
        """Return string with information about file."""
        return f'records: {len(self._records)}'
        # return '\n '.join(f'Record {i}\n{format_dict(r, "  ", trim=0)}'
        #                   for i, r in enumerate(self._records))

    def __getitem__(self, key: int, /) -> Record:
        """Return selected record."""
        return self._records[key]

    def __len__(self) -> int:
        """Return number of records."""
        return len(self._records)

    def __iter__(self) -> Iterator[Record]:
        """Return iterator over records."""
        return iter(self._records)


class GlobalsAscii(LfdFile):
    """Globals ASCII lifetime data.

    Globals ASCII files contain array and meta data of a single frequency
    domain lifetime measurement, stored as human readable ASCII string.
    Consecutive measurements are stored in separate files with increasing file
    extension numbers. The format is also used by ISS and FLOP97 software.

    The metadata can be accessed via dictionary ``getitem`` interface.
    Keys are lower case with spaces replaced by underscores.

    Parameters:
        filename:
            Name of file to open.

    Examples:
        >>> with GlobalsAscii(DATA / 'FLOP.001') as f:
        ...     print(f['experiment'], f.asarray().shape)
        ...
        LIFETIME (5, 20)

    """

    _filemode = 'r'
    _fileencoding = 'cp1252'
    _filepattern = r'.*\.(\d){3}$'
    _figureargs: ClassVar[dict[str, Any]] = {'figsize': (6, 5)}

    _record: dict[str, Any]

    @override
    def _init(self, **kwargs: Any) -> None:
        """Read file and parse into dictionary and data array."""
        assert self._fh is not None
        if self._fh.read(5) != 'TITLE':
            raise LfdFileError(self)

        self._fh.seek(0)
        content = self._fh.read()
        self._fsize = len(content)
        # parse keys and values
        self._record = {}
        matches = re.findall(
            r'(.*?)(?:\((.*)\))?:\s(.*)', content, re.IGNORECASE
        )
        for match in matches:
            key, unit, value = match
            key = key.lower().strip().replace(' ', '_')
            unit = unit.strip()
            value = astype(value.strip())
            self._record[key] = value
            if unit:
                self._record[key + '_unit'] = unit
        # extract data array
        match = re.search(
            r'DATA:(.*)[\r\n]([-+\.\d\s\r\n]*)ENDDATA', content, re.IGNORECASE
        )
        assert match is not None
        labels = tuple(d.strip().title() for d in match.group(1).split(', '))
        datastr = match.group(2)
        try:
            data = numpy.fromstring(datastr, dtype=numpy.float32, sep=' ')
            data = data.reshape((len(labels), -1), order='F')
        except ValueError:
            # try to reconstruct numbers not separated by spaces
            if self._record['experiment'] != 'LIFETIME':
                raise
            data_list: list[float] = []
            for line in datastr.splitlines():
                items = line.split('.')
                data_list.extend(
                    (
                        float(items[0][0:] + '.' + items[1][:7]),
                        float(items[1][7:] + '.' + items[2][:3]),
                        float(items[2][3:] + '.' + items[3][:3]),
                        float(items[3][3:] + '.' + items[4][:3]),
                        float(items[4][3:] + '.' + items[5]),
                    )
                )
            data = numpy.array(data_list, dtype=numpy.float32)
            data = data.reshape((len(labels), -1), order='F')
        self.__data = data
        self._record['data_shape'] = self.__data.shape
        self._record['data'] = labels
        self.close()

    @override
    def _asarray(self, **kwargs: Any) -> NDArray[numpy.float32]:
        """Return array data as NumPy array."""
        return self.__data.copy()

    @override
    def _plot(self, figure: Figure, /, **kwargs: Any) -> None:
        """Plot phase and modulation vs log of frequency."""
        assert pyplot is not None
        if self['experiment'] != 'LIFETIME':
            pyplot.title(f"Can not display {self['experiment']} data")
            return
        pyplot.subplots_adjust(bottom=0.12)
        data = self.asarray()
        # phase and modulation
        ax = pyplot.subplot2grid((3, 1), (0, 0), colspan=2, rowspan=2)
        ax.set_title(self._filename)
        ax.set_xlim([data[0][0], data[0][-1]])
        ax.semilogx(data[0], data[1], 'bx-', label='Phase (\xb0)')
        ax.semilogx(data[0], data[3] * 100, 'gx-', label='Modulation (%)')
        ax.xaxis.set_visible(False)
        ax.legend(loc='center left')
        # delta
        ax = pyplot.subplot2grid((3, 1), (2, 0), sharex=ax)
        ax.set_xlim([data[0][0], data[0][-1]])
        ax.semilogx(data[0], data[2], 'bx-')
        ax.semilogx(data[0], data[4] * 100, 'gx-')
        ax.set_xlabel('Frequency (MHz)')

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image data to TIFF file."""
        msg = 'GlobalsAscii file does not contain image data'
        raise ValueError(msg)

    @override
    def _str(self) -> str:
        """Return string with information about file."""
        return format_dict(self._record)

    def __getitem__(self, key: str, /) -> Any:
        """Return value of key in record."""
        return self._record[key]


class VistaIfi(LfdFile):
    """VistaVision fluorescence intensity image.

    VistaVision IFI files contain multi-dimensional confocal intensity images.

    After a header of 256 bytes, the images are stored as float32 in
    TCZYX order. Singleton leading dimensions are omitted.

    Parameters:
        filename:
            Name of file to open.

    Examples:
        >>> f = VistaIfi(DATA / 'vista.ifi')
        >>> data = f.asarray()
        >>> f.axes
        'CYX'
        >>> print(f.header.dwelltime)
        0.1
        >>> data.shape
        (2, 128, 128)
        >>> f.totiff(TEMP / '_vista.ifi.tif')
        >>> f.close()

    """

    _filepattern = r'.*\.ifi$'

    header: numpy.recarray[Any, Any]
    """File header."""

    _header_t = numpy.dtype(
        [
            # undocumented file header
            ('signature', 'S10'),  # 'VISTAIMAGE'
            ('version', 'u1'),
            ('image_type', 'u1'),
            ('channel_bits', 'u1'),
            ('compression', 'u1'),
            ('dimensions', 'u2', 3),  # XYZ
            ('boundaries', 'f4', 6),  # x0, x1, y0, y1, z0, z1
            ('dwelltime', 'f4'),
            ('_padding', 'u1', 45),  # bytes 48-92
            ('n_channels', 'u2'),
            ('n_time_series', 'u2'),
            ('pixel_interval', 'f4'),
            ('line_interval', 'f4'),
            ('frame_interval', 'f4'),
            ('n_frames_integrated', 'u2'),
        ]
    )

    @override
    def _init(self, **kwargs: Any) -> None:
        """Read header and metadata from file."""
        assert self._fh is not None
        self.header = h = numpy.rec.fromfile(  # type: ignore[call-overload]
            self._fh, self._header_t, shape=1, byteorder='<'
        )[0]
        if h['signature'] != b'VISTAIMAGE':
            raise LfdFileError(self)
        if h['version'] != 4:
            logger().warning(
                f'unrecognized VistaIfi file version {h["version"]}'
            )
        sizex, sizey, sizez = (int(i) for i in h['dimensions'])

        sizec = int(h['n_channels'])
        if sizec <= 0:
            sizec = len(self.channel_indices)
        sizec = max(sizec, 1)

        # calculate number of time points from data size
        spatial = max(sizez, 1) * sizey * sizex
        data_bytes = self._filesize - 256
        frame_bytes = sizec * spatial * 4
        if frame_bytes > 0:
            sizet, remainder = divmod(data_bytes, frame_bytes)
            if sizet < 1:
                msg = (
                    f'data size {data_bytes} is smaller than '
                    f'frame size {frame_bytes}'
                )
                raise LfdFileError(self, msg)
            if remainder != 0:
                logger().warning(
                    f'VistaIfi data size {data_bytes} is not a multiple of '
                    f'frame size {frame_bytes}; '
                    f'ignoring {remainder} trailing bytes'
                )
        else:
            sizet = 1

        shape: list[int] = []
        axes = ''
        if sizet > 1:
            shape.append(sizet)
            axes += 'T'
        if sizec > 1:
            shape.append(sizec)
            axes += 'C'
        if sizez > 1:
            shape.append(sizez)
            axes += 'Z'
        shape.extend([sizey, sizex])
        axes += 'YX'

        self.shape = tuple(shape)
        self.axes = axes
        self.dtype = numpy.dtype(numpy.float32)

    def __getitem__(self, key: str, /) -> Any:
        """Return header attribute."""
        return self.header[key]

    @property
    def channel_indices(self) -> tuple[int, ...]:
        """Indices of valid channels."""
        bits = self.header['channel_bits']
        return tuple(i for i in range(8) if bits & 2**i)

    @override
    def _asarray(self, **kwargs: Any) -> NDArray[numpy.float32]:
        """Return image data from file."""
        assert self._fh is not None
        assert self.shape is not None
        assert self.dtype is not None
        self._fh.seek(256)
        data = numpy.fromfile(self._fh, '<f4', product(self.shape))
        return data.reshape(self.shape)

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image data to TIFF file."""
        update_kwargs(kwargs, metadata={'axes': self.axes})
        data = self.asarray()
        tif.write(data, **kwargs)

    @override
    def _str(self) -> str | None:
        """Return additional information about file."""
        assert self._header_t.names is not None
        return indent(
            'header:',
            *(
                f'{k}: {self.header[k]}'[:64]
                for k in self._header_t.names
                if k[0] != '_'
            ),
        )


class VistaIfli(LfdFile):
    """VistaVision fluorescence lifetime image.

    VistaVision IFLI files contain phasor images for several
    positions, wavelengths, time points, channels, slices, and frequencies
    from analog or digital frequency domain fluorescence lifetime measurements.
    After a version dependent header of 1024 bytes, the image is stored as
    a 9-dimensional arrays of float32 and shape
    (position, wavelength, time, channel, Z, Y, X, frequency, sample).
    The phasor array has three samples: the average intensity (DC) and the
    real (g) and imaginary (s) parts of the phasor.
    Additional metadata may be stored in an associated XML file.

    Parameters:
        filename:
            Name of file to open.

    Examples:
        >>> f = VistaIfli(DATA / 'vista.ifli')
        >>> data = f.asarray(memmap=True)
        >>> f.header['ModFrequency']
        (48000000.0, 96000000.0)
        >>> data.shape
        (1, 1, 1, 2, 1, 128, 128, 2, 3)
        >>> f.totiff(TEMP / '_vista.ifli.tif')
        >>> f.close()

    """

    _filepattern = r'.*\.ifli$'
    _figureargs: ClassVar[dict[str, Any]] = {'figsize': (8, 7.5)}

    header: dict[str, Any]
    """Metadata from file header."""

    offsets: dict[str, Any]
    """Data offsets from file header."""

    @override
    def _init(self, **kwargs: Any) -> None:
        """Read header and metadata from file."""
        assert self._fh is not None
        fh = self._fh

        signature = fh.read(13)
        if signature[:12] != b'VistaFLImage':
            raise LfdFileError(self)

        header: dict[str, Any] = {}
        header['Version'] = version = signature[12]

        fields = {}
        if version >= 16:
            fields['SpectralLifetime'] = '?'
            fields['SpectralPhasor'] = '?'
            fields['SpectralIntensity'] = '?'
        if version >= 15:
            fields['HistogramResolution'] = 'I'
        fields['ChannelNumbers'] = 'I' if version >= 14 else 'B'
        fields['CompressionType'] = 'B'
        fields['XYZCTsize'] = '5H'
        fields['XYZCTrange'] = '6f'  # x0, x1, y0, y1, z0, z1
        fields['CoordinateUnit'] = 'B'  # unknown, px, um, mm
        fields['PixelTime'] = 'f'
        fields['PixelIntervalTime'] = 'f'
        fields['LineIntervalTime'] = 'f'
        fields['FrameIntervalTime'] = 'f'
        fields['ModFrequencyCount'] = 'i'
        fields['CrossCorrelationFrequency'] = 'f'
        fields['FrameRepeat'] = 'H'
        read_record(header, fields, fh)

        header['FrameRepeat'] = max(header['FrameRepeat'], 1)

        sizex, sizey, sizez, sizec, sizet = header['XYZCTsize']
        sizef = header['ModFrequencyCount']
        sizer = 1
        sizee = 1

        fh.seek(256)
        offsets: dict[str, int] = {}
        inttype = 'Q' if version >= 7 else 'I'
        fields = {
            'PhasorPixelData': inttype,
            'TimeTags': inttype,
            'ModFrequency': inttype,
            'RefLifetime': inttype,
            'RefDCPhasor': inttype,
            'PhasorStdErrPixelData': inttype,
            'AnalysisData': inttype,
            'PseriesInfo': inttype,
            'SpectrumInfo': inttype,
            'TimeSeriesExternalClockFrequencies': inttype,
        }
        if version >= 11:
            fields['PlimInfo'] = inttype
        if version >= 12:
            fields['FrameScanPlaneInfo'] = inttype
        fields['CommentsInfo'] = inttype
        read_record(offsets, fields, fh)

        if offsets['PhasorPixelData'] == 0:
            offsets['PhasorPixelData'] = 256
        if offsets['ModFrequency'] == 0:
            offsets['ModFrequency'] = 70

        if header['CompressionType'] != 0:
            msg = (
                f'VistaIfli compression {header["CompressionType"]} '
                'not supported'
            )
            raise NotImplementedError(msg)

        if sizet > 0:
            if offsets['TimeTags'] > 0:
                fh.seek(offsets['TimeTags'])
                header['TimeTags'] = struct.unpack(
                    f'<{sizet}f', fh.read(sizet * 4)
                )
            if (
                version >= 8
                and offsets['TimeSeriesExternalClockFrequencies'] > 0
            ):
                fh.seek(offsets['TimeSeriesExternalClockFrequencies'])
                header['TimeSeriesExternalClockFrequencies'] = struct.unpack(
                    f'<{sizet}f', fh.read(sizet * 4)
                )
        if offsets['PseriesInfo'] > 0:
            fh.seek(offsets['PseriesInfo'])
            sizer, header['PseriesInfoMode'] = struct.unpack('<HH', fh.read(4))
            header['PseriesInfo'] = struct.unpack(
                f'<{sizer * 3}f', fh.read(sizer * 12)
            )
        if version >= 13 and offsets['SpectrumInfo'] > 0:
            fh.seek(offsets['SpectrumInfo'])
            sizee = struct.unpack('<H', fh.read(2))[0]
            header['SpectrumInfo'] = struct.unpack(
                f'<{sizee}f', fh.read(sizee * 4)
            )
        if version >= 11 and offsets['PlimInfo'] > 0:
            fh.seek(offsets['PlimInfo'])
            header['PlimInfo'] = struct.unpack('<f', fh.read(4))[0]
        if version >= 12 and offsets['FrameScanPlaneInfo'] > 0:
            fh.seek(offsets['FrameScanPlaneInfo'])
            header['FrameScanPlaneInfo'] = struct.unpack('<f', fh.read(4))
        if version >= 9 and offsets['CommentsInfo'] > 0:
            fh.seek(offsets['CommentsInfo'])
            size, hdrlen = uleb128(fh.read(4))
            if size > 0:
                fh.seek(offsets['CommentsInfo'] + hdrlen)
                try:
                    header['Comments'] = fh.read(size).decode()
                except UnicodeDecodeError:
                    logger().warning('failed to read CommentsInfo')
        if offsets['ModFrequency'] > 0:
            fh.seek(offsets['ModFrequency'])
            header['ModFrequency'] = struct.unpack(
                f'<{sizef}f', fh.read(sizef * 4)
            )

        offset = offsets['RefLifetime']
        if offset == 0:
            offset = offsets['ModFrequency'] + sizef * 4 + 4
        fh.seek(offset)
        header['RefLifetime'] = struct.unpack(f'<{sizec}f', fh.read(sizec * 4))
        if version >= 10:
            header['RefLifetimeFrac'] = struct.unpack(
                f'<{sizec}f', fh.read(sizec * 4)
            )
            header['RefLifetime2'] = struct.unpack(
                f'<{sizec}f', fh.read(sizec * 4)
            )
        else:
            header['RefLifetimeFrac'] = (1.0,) * sizec
            header['RefLifetime2'] = (0.0,) * sizec

        offset = offsets['RefDCPhasor']
        if offset == 0:
            offset = offsets['ModFrequency'] + sizef * 4 + 8
        fh.seek(offset)
        header['RefDCPhasor'] = numpy.frombuffer(
            fh.read(sizec * sizef * 3 * 4), numpy.float32
        ).reshape((sizec, sizef, 3))

        if sizer > 1 or sizee > 1:
            # TODO: Support for multi-positional or spectral VistaIfli
            logger().warning(
                'Support for multi-positional or spectral VistaIfli files is '
                'experimental. Please submit a sample file.'
            )

        self.axes = 'RETCZYXFS'
        self.shape = (
            sizer,
            sizee,
            sizet,
            sizec,
            sizez,
            sizey,
            sizex,
            sizef,
            3,
        )
        self.dtype = numpy.dtype(numpy.float32)
        self.header = header
        self.offsets = offsets

    @property
    def channel_indices(self) -> tuple[int, ...]:
        """Indices of valid channels."""
        assert self.shape is not None
        bits = self.header['ChannelNumbers']
        return tuple(i for i in range(self.shape[3]) if bits & 2**i)

    @override
    def asarray(self, *, memmap: bool = False, **kwargs: Any) -> NDArray[Any]:
        """Return average intensity and phasor coordinates from file.

        The returned array is of shape (position, wavelength, time, channel,
        Z, Y, X, frequency, sample) and type float32.
        The three samples are the average intensity (DC) and the real (g) and
        imaginary (s) parts of the phasor.

        Parameters:
            memmap:
                Use ``numpy.memmap`` to read array.

        """
        self._seek()
        return self._asarray(memmap=memmap, **kwargs)

    @override
    def _asarray(self, *, memmap: bool = False, **kwargs: Any) -> NDArray[Any]:
        """Return average intensity and phasor coordinates from file."""
        assert self._fh is not None
        assert self.shape is not None
        offset = self.offsets['PhasorPixelData']
        if memmap:
            return numpy.memmap(
                self._fh,
                dtype='<f4',
                mode='r',
                offset=offset,
                shape=self.shape,
                **kwargs,
            )
        self._fh.seek(offset)
        phasor = numpy.fromfile(self._fh, '<f4', product(self.shape))
        return phasor.reshape(self.shape)

    @override
    def _plot(self, figure: Figure, /, **kwargs: Any) -> None:
        """Display images stored in file."""
        assert pyplot is not None
        data = self.asarray()
        data[..., 0] /= numpy.max(data[..., 0])
        data = numpy.moveaxis(data, -1, 0)
        data = numpy.moveaxis(data, -1, -3)
        imshow(
            data,
            figure=figure,
            title=self._filename,
            vmin=-1,
            vmax=1,
            photometric='MINISBLACK',
        )

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image data to TIFF file."""
        update_kwargs(kwargs, contiguous=False)
        data = self.asarray()
        data = numpy.moveaxis(data, -2, 0)
        data = numpy.moveaxis(data, -1, 0)
        tif.write(data, **kwargs)

    @override
    def _str(self) -> str | None:
        """Return additional information about file."""
        return indent(
            'header:',
            *(
                f'{name}: {value}'
                for name, value in self.header.items()
                if name != 'Comments'
            ),
            *(
                f'{name}Offset: {value}'
                for name, value in self.offsets.items()
            ),
            (
                f'Comments:\n{self.header["Comments"]}'
                if 'Comments' in self.header
                else ''
            ),
        )


class VistaTdflim(LfdFile):
    """ISS Vista time-domain fluorescence lifetime image.

    VistaTdflim files are ZIP archives containing acquisition metadata in
    ``dataProps/Core.xml`` and raw photon histogram data in
    ``data/PrimaryDecayData.bin``.

    Two binary format variants exist, identified by the ``<FileVersion>``
    element in the XML:

    - Version 1 (``<FileVersion>`` absent):
      uint16, dimension order TCYXH.
    - Version 2 (``<iVersionNumber>2</iVersionNumber>``):
      uint32, dimension order TCYX(H+2).
      The last dimension contains two trailing uint32 words per pixel
      (reserved zero word and a pre-computed float32 lifetime preview).

    The returned array has shape (T, C, Y, X, H), where T is the number
    of time series points, C is the channel count, Y and X are spatial
    dimensions, and H is the photon histogram bin count.

    Parameters:
        filename:
            Name of file to open.

    Examples:
        >>> with VistaTdflim(DATA / 'version1.iss-tdflim') as f:
        ...     data = f.asarray()
        ...     f.axes
        ...
        'TCYXH'
        >>> data.shape
        (1, 2, 128, 128, 1024)
        >>> with VistaTdflim(DATA / 'version2.iss-tdflim') as f:
        ...     data = f.asarray()
        ...     data.shape
        ...
        (1, 1, 128, 128, 4096)

    """

    _filepattern = r'.*\.(iss-tdflim|tdflim)$'

    attrs: dict[str, Any]
    """Metadata from Core.xml."""

    coords: dict[str, NDArray[Any]]
    """Coordinate arrays keyed by one-letter axis codes."""

    @override
    def _init(self, **kwargs: Any) -> None:
        """Read and parse metadata from Core.xml inside ZIP archive."""
        from xml.etree import ElementTree

        assert self._fh is not None
        try:
            with zipfile.ZipFile(self._fh) as zf:
                xml_files = [
                    n for n in zf.namelist() if n.endswith('Core.xml')
                ]
                if not xml_files:
                    raise LfdFileError(self, 'Core.xml not found')
                with zf.open(xml_files[0]) as fh:
                    root = ElementTree.parse(fh).getroot()  # noqa: S314
                bin_files = [
                    n
                    for n in zf.namelist()
                    if n.endswith('PrimaryDecayData.bin')
                ]
                if not bin_files:
                    raise LfdFileError(self, 'PrimaryDecayData.bin not found')
                bin_size = zf.getinfo(bin_files[0]).file_size
        except zipfile.BadZipFile as exc:
            raise LfdFileError(self) from exc

        data_type = root.findtext('DataType')
        if data_type != 'TDFlimData':
            raise LfdFileError(
                self,
                f'unsupported DataType {data_type!r}, expected TDFlimData',
            )

        # parse dimensions
        dims = root.find('Dimensions')
        pcs = root.find('PhotonCountingSettings')
        if dims is None or pcs is None:
            raise LfdFileError(self, 'missing required XML elements')

        def _int(node: ElementTree.Element, tag: str) -> int:
            el = node.find(tag)
            if el is None or not el.text:
                raise LfdFileError(self, f'<{tag}> not found')
            return int(el.text.strip())

        def _float(node: ElementTree.Element, tag: str) -> float:
            el = node.find(tag)
            if el is None or not el.text:
                raise LfdFileError(self, f'<{tag}> not found')
            return float(el.text.strip())

        sizet = _int(dims, 'TimeSeriesCount')
        sizec = _int(dims, 'ChannelCount')
        sizey = _int(dims, 'FrameHeight')
        sizex = _int(dims, 'FrameWidth')
        sizeh = _int(pcs, 'AdcResolution')

        fv_node = root.find('FileVersion')
        if fv_node is not None:
            iv = fv_node.find('iVersionNumber')
            file_version = (
                int(iv.text.strip()) if iv is not None and iv.text else 1
            )
        else:
            file_version = 1

        size = sizet * sizec * sizey * sizex
        if file_version == 1:
            expected = size * sizeh * 2
            if bin_size != expected:
                raise LfdFileError(
                    self,
                    f'binary size mismatch (version 1): '
                    f'expected {expected}, got {bin_size}',
                )
            self.dtype = numpy.dtype(numpy.uint16)
        elif file_version == 2:
            expected = size * (sizeh + 2) * 4
            if bin_size != expected:
                raise LfdFileError(
                    self,
                    f'binary size mismatch (version 2): '
                    f'expected {expected}, got {bin_size}',
                )
            self.dtype = numpy.dtype(numpy.uint32)
        else:
            raise LfdFileError(
                self, f'unsupported file version {file_version!r}'
            )

        # parse metadata attributes
        channel_ids_node = root.find('ChannelIds')
        if channel_ids_node is not None:
            channel_ids = [
                int(el.text.strip())
                for el in channel_ids_node.findall('ChannelId')
                if el.text
            ]
        else:
            channel_ids = list(range(sizec))
        if len(channel_ids) != sizec:
            channel_ids = list(range(sizec))

        units = {
            'micrometer': 'um',
            'nanometer': 'nm',
            'millimeter': 'mm',
            'pixel': 'px',
        }
        coord_unit_type = root.findtext('CoordUnitType') or ''
        spatial_unit = units.get(coord_unit_type.lower(), coord_unit_type)

        tac_time_range = _float(pcs, 'TacTimeRange')

        ef_node = root.find('.//ExcitationFrequency')
        if ef_node is not None and ef_node.text:
            frequency = float(ef_node.text.strip()) / 1e6
        else:
            frequency = 1e3 / tac_time_range

        self.attrs = {
            'file_version': file_version,
            'datetime_stamp': root.findtext('DateTimeStamp') or '',
            'channel_ids': channel_ids,
            'frequency': frequency,
            'tac_time_range': tac_time_range,
            'macro_time_clock_frequency': _float(
                pcs, 'MacroTimeClockFrequency'
            ),
            'pixel_dwell_time': _float(root, 'PixelDwellTime'),
            'coord_unit_type': coord_unit_type,
            'spatial_unit': spatial_unit,
        }

        # parse axes coordinates
        self.coords = {}
        time_series = root.find('TimeSeries')
        if time_series is not None:
            tags_node = time_series.find('TimeSeriesTags')
            if tags_node is not None:
                tags = [
                    float(el.text.strip())
                    for el in tags_node.findall('TimeTag')
                    if el.text
                ]
                if len(tags) == sizet:
                    self.coords['T'] = numpy.asarray(tags, dtype=numpy.float64)

        self.coords['C'] = numpy.asarray(channel_ids, dtype=numpy.uint16)

        boundary = root.find('Boundary')
        if boundary is not None:
            frame_top = boundary.findtext('FrameTop')
            frame_bottom = boundary.findtext('FrameBottom')
            frame_left = boundary.findtext('FrameLeft')
            frame_right = boundary.findtext('FrameRight')

            if frame_top is not None and frame_bottom is not None:
                self.coords['Y'] = numpy.linspace(
                    float(frame_top),
                    float(frame_bottom),
                    sizey,
                    endpoint=False,
                )
            if frame_left is not None and frame_right is not None:
                self.coords['X'] = numpy.linspace(
                    float(frame_left),
                    float(frame_right),
                    sizex,
                    endpoint=False,
                )

            bnd_width = boundary.findtext('FrameWidth')
            bnd_height = boundary.findtext('FrameHeight')
            if bnd_width is not None:
                self.attrs['frame_width'] = float(bnd_width)
            if bnd_height is not None:
                self.attrs['frame_height'] = float(bnd_height)

        self.coords['H'] = numpy.linspace(
            0, tac_time_range, sizeh, endpoint=False
        )

        self.shape = (sizet, sizec, sizey, sizex, sizeh)
        self.axes = 'TCYXH'

    @override
    def _asarray(self, **kwargs: Any) -> NDArray[Any]:
        """Return photon histogram array of shape (T, C, Y, X, H)."""
        assert self._fh is not None
        assert self.shape is not None
        assert self.dtype is not None
        sizet, sizec, sizey, sizex, sizeh = self.shape
        file_version = self.attrs['file_version']

        with zipfile.ZipFile(self._fh) as zf:
            bin_files = [
                n for n in zf.namelist() if n.endswith('PrimaryDecayData.bin')
            ]
            with zf.open(bin_files[0]) as fh:
                raw = fh.read()

        if file_version == 1:
            data = numpy.frombuffer(raw, dtype=numpy.uint16)
            return data.reshape(self.shape).copy()
        # version 2: each pixel has H uint32 counts + 2 uint32 footer words
        data32 = numpy.frombuffer(raw, dtype=numpy.uint32)
        counts = data32.reshape(sizet * sizec * sizey * sizex, sizeh + 2)[
            :, :sizeh
        ]
        return counts.reshape(self.shape).copy()

    def lifetime(self) -> NDArray[numpy.float32]:
        """Return lifetime image from version 2 file as NumPy array.

        The returned array has shape (T, C, Y, X) and type float32.
        The lifetime values are pre-computed by the ISS Vista acquisition
        software.

        """
        assert self._fh is not None
        assert self.shape is not None
        if self.attrs['file_version'] != 2:
            msg = 'lifetime is only available for version 2 files'
            raise ValueError(self, msg)
        sizet, sizec, sizey, sizex, sizeh = self.shape
        with zipfile.ZipFile(self._fh) as zf:
            bin_file = next(
                n for n in zf.namelist() if n.endswith('PrimaryDecayData.bin')
            )
            with zf.open(bin_file) as fh:
                buffer = fh.read()
        # layout: (pixels, H + 2); last column is float32 lifetime
        lifetime = numpy.frombuffer(buffer, dtype=numpy.float32)
        lifetime = lifetime.reshape((sizet, sizec, sizey, sizex, sizeh + 2))
        return lifetime[..., -1].copy()

    @override
    def _plot(self, figure: Figure, /, **kwargs: Any) -> None:
        """Display data in matplotlib figure."""
        assert pyplot is not None
        update_kwargs(kwargs, cmap='viridis')
        pyplot.subplots_adjust(bottom=0.07, top=0.93)

        channel = kwargs.pop('channel', 0)

        data = self.asarray()
        image = numpy.mean(data[:, channel], axis=(0, -1))
        hist = numpy.mean(data, axis=(0, 2, 3))

        ax = pyplot.subplot2grid((3, 1), (0, 0), colspan=2, rowspan=2)
        ax.set_title(self._filename + f' (Ch{channel})')
        ax.imshow(image, **kwargs)
        ax = pyplot.subplot2grid((3, 1), (2, 0))
        ax.set_title('Mean')
        ax.set_xlim([0, hist.shape[-1] - 1])
        ax.set_xlabel('Histogram bin')
        for h in hist:
            ax.plot(h)

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image data to TIFF file."""
        update_kwargs(kwargs, metadata={'axes': self.axes})
        tif.write(self.asarray(), **kwargs)

    @override
    def _str(self) -> str | None:
        """Return additional information about file."""
        return indent(
            'attrs:',
            *(f'{k}: {v}' for k, v in self.attrs.items()),
        )


class FlimfastFlif(LfdFile):
    """FlimFast fluorescence lifetime image.

    FlimFast FLIF files contain camera images and metadata of frequency-domain
    fluorescence lifetime measurements.
    A 640-byte header is followed by a variable number of uint16 images,
    each preceded by a 64-byte record.

    Parameters:
        filename:
            Name of file to open.

    Examples:
        >>> f = FlimfastFlif(DATA / 'flimfast.flif')
        >>> data = f.asarray()
        >>> float(f.header.frequency)
        80.652...
        >>> float(f.records['phase'][31])
        348.75
        >>> int(data[31, 219, 299])
        366
        >>> f.totiff(TEMP / '_flimfast.flif.tif')
        >>> f.close()

    """

    _filepattern = r'.*\.flif$'
    _figureargs: ClassVar[dict[str, Any]] = {'figsize': (6, 7)}

    header: numpy.recarray[Any, Any]
    """File header."""

    records: numpy.recarray[Any, Any]
    """Frame header."""

    _header_t = numpy.dtype(
        [
            ('magic', 'S8'),  # '\211FLF\r\n0\n'
            ('creator', 'S120'),
            ('date', 'S32'),
            ('comments', 'S351'),
            ('_', 'u1'),
            ('fileprec', '<u2'),
            ('records', '<u2'),
            ('phases', '<i4'),
            ('width', '<i4'),
            ('height', '<i4'),
            ('dataprec', '<i4'),
            ('background', '<i4'),
            ('camframes', '<i4'),
            ('cambin', '<i4'),
            ('roileft', '<i4'),
            ('roitop', '<i4'),
            ('frequency', '<f4'),
            ('ref_tauphase', '<f4'),
            ('measured_phase', '<f4'),
            ('measured_mod', '<f4'),
            ('start', '<u4'),
            ('duration', '<u4'),
            ('phaseoffset', '<f4'),
            ('ref_taumod', '<f4'),
        ]
    )  # ('padding', 'i4', 14)

    _record_t = numpy.dtype(
        [
            ('index', '<i4'),
            ('order', '<i4'),
            ('phase', '<f4'),
            ('integrated', '<i4'),
            ('time', '<u4'),
        ]
    )  # ('padding', 'u4', 11)

    @override
    def _init(self, **kwargs: Any) -> None:
        """Read header and record metadata from file."""
        assert self._fh is not None
        if not self._fh.read(8) == b'\211FLF\r\n0\n':
            raise LfdFileError(self)
        self._fh.seek(0)
        h = self.header = numpy.rec.fromfile(
            # type: ignore[call-overload]
            self._fh,
            self._header_t,
            shape=1,
            byteorder='<',
        )[0]
        h['creator'] = stripnull(h.creator)
        h['date'] = stripnull(h.date)
        h['comments'] = stripnull(h.comments)
        if not (
            h.magic == b'\211FLF\r\n0\n'
            and 1 <= h.width <= 4096
            and 1 <= h.height <= 4096
            and 1 <= h.phases <= 1024
            and 2 <= h.records <= 1024
        ):
            raise LfdFileError(self)
        self.records = numpy.recarray((h.phases,), self._record_t)
        stride = 11 * 4 + 2 * h.width * h.height  # padding + image
        self._fh.seek(14 * 4, 1)  # header padding
        for i in range(h.phases):
            self.records[i] = numpy.rec.fromfile(
                # type: ignore[call-overload]
                self._fh,
                self._record_t,
                shape=1,
                byteorder='<',
            )[0]
            self._fh.seek(stride, 1)
        self.shape = int(h.records), int(h.height), int(h.width)
        self.dtype = numpy.dtype('<u2')
        self.axes = 'PYX'

    @override
    def _asarray(self, **kwargs: Any) -> NDArray[numpy.uint16]:
        """Return images as uint16 array of shape (records, height, width)."""
        assert self._fh is not None
        assert self.shape is not None
        assert self.dtype is not None
        p, h, w = self.shape
        data = numpy.empty((p, h * w), numpy.uint16)
        self._fh.seek(640 + 64)
        for i in range(p):
            data[i] = numpy.fromfile(self._fh, self.dtype, h * w)
            self._fh.seek(64, 1)
        return data.reshape(self.shape)

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write phase images and metadata to TIFF file."""
        metadata = {}
        dtypes: dict[str, Any] = {
            'f': float,
            'i': int,
            'u': int,
            'S': lambda x: str(x, 'latin-1'),
        }
        for name, dtype in self.header.dtype.fields.items():
            if name not in {'_', 'magic'}:
                metadata[name] = dtypes[dtype[0].kind](self.header[name])
        for name, dtype in self.records.dtype.fields.items():
            metadata[name] = [
                dtypes[dtype[0].kind](i) for i in self.records[name]
            ]
        update_kwargs(kwargs, contiguous=True, metadata=metadata)
        for data in self.asarray():
            tif.write(data, **kwargs)

    @override
    def _str(self) -> str | None:
        """Return file header as string."""
        assert self._header_t.names is not None
        return '\n'.join(
            (f'{name}: {getattr(self.header, name)}')[:79]
            for name in self._header_t.names[1:]
            if not name.startswith('_')
        )


class FlimageBin(LfdFile):
    """FLImage fluorescence lifetime image.

    FLImage BIN files contain referenced fluorescence lifetime image data
    from frequency-domain measurements.
    Three 300x220 big-endian float32 images are stored in separate files,
    in one of two variants: phase images (intensity ``.int.bin``, phase
    ``.phi.bin``, modulation ``.mod.bin``) or lifetime images (intensity
    ``.int.bin``, apparent lifetime from phase ``.tph.bin``, apparent
    lifetime from modulation ``.tmd.bin``).
    Phase values are in degrees, modulation in percent.

    Parameters:
        filename:
            Name of file to open.

    Examples:
        >>> with FlimageBin(DATA / 'flimage.int.bin') as f:
        ...     data = f.asarray()
        ...     f.totiff(TEMP / '_flimage.int.bin.tif')
        ...     print(f.shape, data[:, 219, 299])
        ...
        (3, 220, 300) [1.23 111.8 36.93]

    """

    _filepattern = r'.*\.(int|mod|phi|tmd|tph)\.bin$'
    _figureargs: ClassVar[dict[str, Any]] = {'figsize': (6, 7)}

    @override
    def _init(self, **kwargs: Any) -> None:
        """Verify file size is 264000."""
        if self._filesize != 264000:
            raise LfdFileError(self)
        self.shape = 220, 300
        self.dtype = numpy.dtype('>f4')
        self.axes = 'YX'

    @classmethod
    @override
    def _components(cls, filename: str, /) -> list[tuple[str, str]]:
        """Return possible names of component files."""
        return [
            (c, filename[:-7] + c + '.bin')
            for c in ('int', 'phi', 'mod', 'tph', 'tmd')
        ]

    @override
    def _asarray(self, **kwargs: Any) -> NDArray[numpy.float32]:
        """Return images as float32 array of shape (220, 300)."""
        assert self._fh is not None
        assert self.dtype is not None
        assert self.shape is not None
        return numpy.fromfile(self._fh, self.dtype).reshape(self.shape)

    @override
    def _plot(self, figure: Figure, /, **kwargs: Any) -> None:
        """Display images stored in files."""
        assert pyplot is not None
        update_kwargs(kwargs, cmap='viridis')
        images = self.asarray()
        pyplot.subplots_adjust(bottom=0.03, top=0.97, hspace=0.1, wspace=0.1)
        axes = [
            pyplot.subplot2grid((3, 2), (0, 0), colspan=2, rowspan=2),
            pyplot.subplot2grid((3, 2), (2, 0)),
            pyplot.subplot2grid((3, 2), (2, 1)),
        ]
        name = [name for name, _ in self.components]
        for i, (img, ax, title) in enumerate(
            zip(
                images,
                axes,
                (self._filename + ' - ' + name[0], name[1], name[2]),
                strict=True,
            )
        ):
            ax.set_title(title)
            if i > 0:
                ax.set_axis_off()
            ax.imshow(img, **kwargs)

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image data to TIFF file."""
        update_kwargs(kwargs, contiguous=False, metadata=None)
        tif.write(self.asarray(), **kwargs)


class FlieOut(LfdFile):
    """Flie fluorescence lifetime image.

    Flie OUT files contain referenced fluorescence lifetime image data
    from frequency-domain measurements.
    Three 300x220 big-endian float32 images are stored in separate files:
    intensity (``off_*.out``), phase (``phi_*.out``), and modulation
    (``mod_*.out``). Phase values are in degrees, modulation in percent.
    No metadata are available.

    Parameters:
        filename:
            Name of file to open.

    Examples:
        >>> with FlieOut(DATA / 'off_flie.out') as f:
        ...     data = f.asarray()
        ...     f.totiff(TEMP / '_off_flie.out.tif')
        ...     print(f.shape, data[:, 219, 299])
        ...
        (3, 220, 300) [91.85 28.24 69.03]

    """

    _filepattern = r'(off|phi|mod)_.*\.out$'
    _figureargs: ClassVar[dict[str, Any]] = {'figsize': (6, 7)}

    @override
    def _init(self, **kwargs: Any) -> None:
        """Verify file size is 264000."""
        if self._filesize != 264000:
            raise LfdFileError(self)
        self.shape = 220, 300
        self.dtype = numpy.dtype('>f4')
        self.axes = 'YX'

    @classmethod
    @override
    def _components(cls, filename: str, /) -> list[tuple[str, str]]:
        """Return possible names of component files."""
        return [(c, c + filename[3:]) for c in ('Off', 'Phi', 'Mod')]

    @override
    def _asarray(self, **kwargs: Any) -> NDArray[numpy.float32]:
        """Return image data as float32 array of shape (220, 300)."""
        assert self._fh is not None
        assert self.dtype is not None
        assert self.shape is not None
        return numpy.fromfile(self._fh, self.dtype).reshape(self.shape)

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image data to TIFF file."""
        update_kwargs(kwargs, contiguous=False, metadata=None)
        tif.write(self.asarray(), **kwargs)

    @override
    def _plot(self, figure: Figure, /, **kwargs: Any) -> None:
        """Display images stored in files."""
        assert pyplot is not None
        update_kwargs(kwargs, cmap='viridis')
        images = self.asarray()
        pyplot.subplots_adjust(bottom=0.03, top=0.97, hspace=0.1, wspace=0.1)
        axes = [
            pyplot.subplot2grid((3, 2), (0, 0), colspan=2, rowspan=2),
            pyplot.subplot2grid((3, 2), (2, 0)),
            pyplot.subplot2grid((3, 2), (2, 1)),
        ]
        for i, (img, ax, title) in enumerate(
            zip(
                images,
                axes,
                (self._filename + ' - Off', 'Phi', 'Mod'),
                strict=True,
            )
        ):
            ax.set_title(title)
            if i > 0:
                ax.set_axis_off()
            ax.imshow(img, **kwargs)


class FliezI16(LfdFile):
    """FLIez integer image.

    FLIez I16 files contain camera images, usually for one phase cycle of
    frequency-domain fluorescence lifetime measurements.
    Several 256x256 uint16 intensity images is stored consecutively.
    No metadata are available.

    Parameters:
        filename:
            Name of file to open.

    Examples:
        >>> with FliezI16(DATA / 'fliez.i16') as f:
        ...     data = f.asarray()
        ...     f.totiff(TEMP / '_fliez.i16.tif')
        ...     print(f.shape, data[::8, 108, 104])
        ...
        (32, 256, 256) [401 538 220 297]

    """

    _filepattern = r'.*\.i16$'

    @override
    def _init(self, **kwargs: Any) -> None:
        """Verify file size is 128 KB."""
        if self._filesize % 131072:
            raise LfdFileError(self)
        self.shape = int(self._filesize // 131072), 256, 256
        self.dtype = numpy.dtype('<u2')
        self.axes = 'IYX'

    @override
    def _asarray(self, **kwargs: Any) -> NDArray[numpy.uint16]:
        """Return images as uint16 array of shape (-1, 256, 256)."""
        assert self._fh is not None
        assert self.dtype is not None
        assert self.shape is not None
        return numpy.fromfile(self._fh, self.dtype).reshape(self.shape)

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image data to TIFF file."""
        tif.write(self.asarray(), **kwargs)


class FliezDb2(LfdFile):
    """FLIez double image.

    FLIez DB2 files contain a sequence of images from fluorescence lifetime
    measurements. The modality of the data stored in different files varies:
    phase intensities, average intensities, phase or modulation.
    A 12-byte header of three int32 values specifies the data shape (x, y, z).
    The float64 image data follows immediately at byte 12. No other metadata
    are available.

    Parameters:
        filename:
            Name of file to open.

    Examples:
        >>> with FliezDb2(DATA / 'fliez.db2') as f:
        ...     data = f.asarray()
        ...     f.totiff(TEMP / '_fliez.db2.tif')
        ...     print(f.shape, data[8, 108, 104])
        ...
        (32, 256, 256) 234.0

    """

    _filepattern = r'.*\.db2$'

    @override
    def _init(self, **kwargs: Any) -> None:
        """Read data shape and verify file size."""
        assert self._fh is not None
        shape = struct.unpack('<iii', self._fh.read(12))
        if self._filesize - 12 != product(shape) * 8:
            raise LfdFileError(self)
        self.shape = shape[::-1]
        self.dtype = numpy.dtype('<f8')
        self.axes = 'IYX'

    @override
    def _asarray(self, **kwargs: Any) -> NDArray[numpy.float64]:
        """Return images as 3D array of float64."""
        assert self._fh is not None
        assert self.dtype is not None
        assert self.shape is not None
        return numpy.fromfile(self._fh, self.dtype).reshape(self.shape)

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image data to TIFF file."""
        tif.write(self.asarray(), **kwargs)


class BioradPic(LfdFile):
    """Bio-Rad(tm) multi-dimensional data.

    Bio-Rad PIC files contain single-channel volume data or multi-channel
    images.

    Image data in uint8 or uint16 format are stored after a 76-byte header.
    Additional metadata are stored after the image data as 96-byte records
    ("notes").

    No official file format specification is available.
    The header structure was obtained from
    https://forums.ni.com/ni/attachments/ni/200/7567/1/file%20format.pdf.
    This implementation does not currently handle multi-file data.

    Parameters:
        filename:
            Name of file to open.

    Examples:
        >>> with BioradPic(DATA / 'biorad.pic') as f:
        ...     data = f.asarray()
        ...     f.totiff(TEMP / '_biorad.pic.tif')
        ...     print(f.shape, data[78, 255, 255])
        ...
        (79, 256, 256) 8

    """

    _filepattern = r'.*\.pic$'
    _filesizemin = 76
    _figureargs: ClassVar[dict[str, Any]] = {'figsize': (8, 6)}

    header: dict[str, Any]
    """Select values of header structure."""

    notes: list[tuple[str, int, int, int, int]]
    """Additional information about images."""

    origin: tuple[float, ...]
    """Position of first pixel or voxel in micrometer."""

    spacing: tuple[float, ...]
    """Spacing of pixels or voxels in micrometer."""

    @override
    def _init(self, **kwargs: Any) -> None:
        """Read header and validate file Id."""
        assert self._fh is not None
        (
            nx,
            ny,
            npic,
            ramp1_min,
            ramp1_max,
            notes,
            byte_format,
            image_number,
            name,
            merged,
            color1,
            file_id,
            ramp2_min,
            ramp2_max,
            color2,
            edited,
            lens,
            mag_factor,
        ) = struct.unpack('<hhhhhIhh32shHHhhHhhf6x', self._fh.read(76))
        if file_id != 12345:
            raise LfdFileError(self)
        self.header = {
            'name': bytes2str(name).strip(),
            'ramp1_min': ramp1_min,
            'ramp1_max': ramp1_max,
            'color1': color1,
            'ramp2_min': ramp2_min,
            'ramp2_max': ramp2_max,
            'color2': color2,
            'image_number': image_number,
            'lens': lens,
            'mag_factor': mag_factor,
            'edited': edited,
            'merged': merged,
        }

        self.dtype = numpy.dtype('<u1' if byte_format else '<u2')
        if npic > 1:
            self.shape = npic, ny, nx
            self.axes = 'IYX'
        else:
            self.shape = ny, nx
            self.axes = 'YX'
        self.notes = []
        self.spacing = ()
        self.origin = ()
        if notes != 0:
            try:
                self.notes, self.spacing, self.origin = self._notes()
            except Exception as exc:
                warnings.warn(f'failed to read PIC notes: {exc}', stacklevel=2)
        ndims = len(self.spacing)
        if npic > 1 and ndims in {2, 3}:
            self.axes = 'ZYX' if ndims == 3 else 'CYX'

    def _notes(
        self,
    ) -> tuple[
        list[tuple[str, int, int, int, int]],
        tuple[float, ...],
        tuple[float, ...],
    ]:
        """Return metadata from notes records in file."""
        assert self._fh is not None
        assert self.dtype is not None
        assert self.shape is not None
        pos = 76 + product(self.shape) * self.dtype.itemsize
        self._fh.seek(pos)
        if self._fh.tell() != pos:
            msg = 'file is too small'
            raise LfdFileError(self, msg)
        more = True
        spacing = []
        origin = []
        notes = []
        while more:
            level, more, notetype, x, y, note = struct.unpack(
                '<hi4xhhh80s', self._fh.read(96)
            )
            note = bytes2str(note).strip()
            # TODO: parse notes to dict
            notes.append((note, notetype, level, x, y))
            if note[:5] == 'AXIS_':
                _index, kind, ori, res = note[5:].split(None, 4)[:4]
                if kind == '001':
                    spacing.append(float(res))
                    origin.append(float(ori))
        return notes, tuple(spacing), tuple(origin)

    @override
    def _asarray(self, **kwargs: Any) -> NDArray[numpy.uint8 | numpy.uint16]:
        """Return image data as array."""
        assert self._fh is not None
        assert self.shape is not None
        assert self.dtype is not None
        self._fh.seek(76)
        data = numpy.fromfile(self._fh, self.dtype, product(self.shape))
        return data.reshape(self.shape)

    @override
    def _plot(self, figure: Figure, /, **kwargs: Any) -> None:
        """Display images stored in file."""
        data = self._asarray()
        imshow(
            data, figure=figure, title=self._filename, photometric='MINISBLACK'
        )

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image data to TIFF file."""
        update_kwargs(
            kwargs,
            metadata={
                'axes': self.axes,
                'spacing': self.spacing,
                'origin': self.origin,
            },
        )
        tif.write(self.asarray(), **kwargs)

    @override
    def _str(self) -> str | None:
        """Return properties as string."""
        return f'spacing: {self.spacing}\norigin: {self.origin}\n' + indent(
            'header:', format_dict(self.header, prefix='')
        )


def bioradpic_write(
    filename: os.PathLike[Any] | str,
    data: ArrayLike,
    /,
    *,
    axis: str = 'Z',
    spacing: Sequence[float] | None = None,
    origin: Sequence[float] | None = None,
    name: str | None = None,
    lens: int = 1,
    mag_factor: float = 1.0,
    image_number: int = 0,
    merged: int = 0,
    edited: int = 0,
    ramp1_min: int = 0,
    ramp1_max: int = 0,
    color1: int = 0,
    ramp2_min: int = 0,
    ramp2_max: int = 0,
    color2: int = 0,
) -> None:
    """Write volume or multi-channel data to Bio-Rad(tm) PIC formatted file.

    This implementation does not currently allow writing multi-file datasets,
    advanced metadata, or color palettes.

    Parameters:
        filename:
            Name of file to write.
        data:
            Data to write.
            Must be two or three-dimensional of type uint8 or uint16.
        spacing, origin:
            Position and spacing of pixel or voxel in micrometer.
        name, lens, mag_factor, image_number, merged, edited, \
        ramp1_min, ramp1_max, color1, ramp2_min, ramp2_max, color2:
            Refer to the Biorad PIC header documentation.

    Examples:
        >>> data = numpy.arange(1000000).reshape((100, 100, 100)).astype('u1')
        >>> bioradpic_write(TEMP / '_test.pic', data)
        >>> with BioradPic(TEMP / '_test.pic') as f:
        ...     assert numpy.array_equal(f.asarray(), data)
        ...

    """
    data = numpy.asarray(data)
    if data.ndim not in {2, 3}:
        msg = 'data must be 2 or 3-dimensional'
        raise ValueError(msg)
    if data.dtype.char not in 'BH':
        msg = 'data type must be uint8 or uint16'
        raise ValueError(msg)
    if data.ndim == 2:
        data = data.reshape((1, data.shape[0], data.shape[1]))
    if name is None:
        name = os.path.split(filename)[-1]
    header = struct.pack(
        '<hhhhhIhh32shHHhhHhhf6b',
        data.shape[2],
        data.shape[1],
        data.shape[0],
        ramp1_min,
        ramp1_max,
        1,
        1 if data.dtype.char == 'B' else 0,
        image_number,
        name[:31].encode('latin1'),
        merged,
        color1,
        12345,
        ramp2_min,
        ramp2_max,
        color2,
        edited,
        lens,
        mag_factor,
        0,
        0,
        0,
        0,
        0,
        0,
    )
    axes = (2, 3, 4, 9) if axis == 'Z' else (2, 3, 4)
    ndim = len(axes) - 1
    if origin is None:
        origin = [0.0] * ndim
    if spacing is None:
        spacing = [1.0] * ndim
    notes = [
        struct.pack(
            '<hi4bhhh80s',
            -1,
            1,
            0,
            0,
            0,
            0,
            20,
            0,
            0,
            b'AXIS_%i 001 %.6e %.6e microns'
            % (axes[i], origin[i], spacing[i]),
        )
        for i in range(ndim)
    ]
    notes.append(
        struct.pack(
            '<hi4bhhh80s',
            -1,
            0,
            0,
            0,
            0,
            0,
            20,
            0,
            0,
            b'AXIS_%i 011 0.000000e+00 1.000000e+00 RGB channel' % axes[-1],
        )
    )
    with open(filename, 'wb') as fh:
        fh.write(header)
        data.tofile(fh)
        fh.write(b''.join(notes))


class Ccp4Map(LfdFile):
    """CCP4 volume data.

    CCP4 MAP files contain 3D volume data. It is used by the Electron
    Microscopy Data Bank to store electron density maps.
    MRC2014 headers and common data modes are supported, but some data modes
    and axis reordering are not.

    - http://emdatabank.org/mapformat.html
    - https://www.ccp4.ac.uk/html/maplib.html
    - ftp://ftp.wwpdb.org/pub/emdb/doc/map_format/EMDB_mapFormat_v1.0.pdf
    - https://www.ccpem.ac.uk/mrc-format/mrc2014/

    Parameters:
        filename:
            Name of file to open.

    Examples:
        >>> with Ccp4Map(DATA / 'ccp4.map') as f:
        ...     data = f.asarray()
        ...     f.totiff(TEMP / '_ccp4.map.tif', compression='zlib')
        ...     print(f.shape, data[100, 100, 100])
        ...
        (256, 256, 256) 1.0

    """

    _filepattern = r'.*\.(map|ccp4)$'
    _filesizemin = 1025

    origin: tuple[float, float, float]
    """Origin of subvolume in real-space units or pixels."""

    version: int
    """MRC format version number."""

    extended_header_type: bytes
    """Type code of extended header."""

    extended_header: bytes
    """Raw extended header data."""

    start: tuple[int, int, int]
    """Position of first section, row, and column (voxel grid units)."""

    cell_interval: tuple[int, int, int]
    """Intervals per unit cell repeat along Z, Y, X."""

    cell_length: tuple[float, float, float]
    """Unit Cell repeats along Z, Y, X in Angstroms."""

    cell_angle: tuple[float, float, float]
    """Unit Cell angles (alpha, beta, gamma) in degrees."""

    map_src: tuple[int, int, int]
    """Relationship of Z, Y, X axes to sections, rows, columns."""

    skew_translation: NDArray[numpy.float64] | None
    """Translation vector."""

    skew_matrix: NDArray[numpy.float64] | None
    """Skew matrix."""

    symboltable: list[bytes]
    """Symmetry records as defined in International Tables."""

    labels: list[bytes]
    """Column labels."""

    density_min: float
    """Minimum density."""

    density_max: float
    """Maximum density."""

    density_mean: float
    """Average density."""

    density_rms: float
    """RMS deviation of map from mean density."""

    spacegoup: int
    """IUCr space group number (1-230)."""

    # TODO: Add support for modes 3, 12, and 101
    _dtypes: ClassVar[dict[int, str]] = {
        0: 'i1',
        1: 'i2',
        2: 'f4',
        4: 'c8',
        5: 'i1',
        6: 'u2',
    }

    @override
    def _init(self, **kwargs: Any) -> None:
        """Read CCP4 file header and symboltable."""
        assert self._fh is not None
        header = self._fh.read(1024)
        if header[208:212] not in {b'MAP ', b'PAM\x00', b'MAP\x00'}:
            msg = f' {header[:32]}'
            raise LfdFileError(self, msg)
        machst = header[212:216]
        try:
            byteorder = {b'DA\x00\x00': '<', b'\x11\x11\x00\x00': '>'}[machst]
        except KeyError:
            byteorder = '='
            warnings.warn(
                f'Ccp4Map: unknown machine stamp: {machst!r}', stacklevel=2
            )
        version = struct.unpack_from(byteorder + 'i', header, 108)[0]
        if 20140 <= version < 100000:
            self.extended_header_type = header[104:108].rstrip(b'\x00 ')
            self.version = version
            self.origin = struct.unpack_from(byteorder + '3f', header, 196)
        else:
            self.extended_header_type = b''
            self.version = 0
            self.origin = (0.0, 0.0, 0.0)
        try:
            (
                nc,
                nr,
                ns,
                mode,  # data type
                ncstart,
                nrstart,
                nsstart,
                nx,
                ny,
                nz,
                x_length,
                y_length,
                z_length,
                alpha,
                beta,
                gamma,
                mapc,
                mapr,
                maps,
                self.density_min,
                self.density_max,
                self.density_mean,
                self.spacegoup,
                nsymbt,  # number of bytes used for storing symmetry operators
                skew_matrix_flag,
                S11,
                S12,
                S13,
                S21,
                S22,
                S23,
                S31,
                S32,
                S33,
                T1,
                T2,
                T3,
                # extra,
                _map,  # b'MAP '
                machst,  # machine stamp,
                self.density_rms,
                nlabl,  # number of labels used
                L0,
                L1,
                L2,
                L3,
                L4,
                L5,
                L6,
                L7,
                L8,
                L9,
            ) = struct.unpack(
                byteorder + '3ii3i3i3f3f3i3fiii9f3f60x4s4sfi'
                '80s80s80s80s80s80s80s80s80s80s',
                header,
            )
        except struct.error as exc:
            raise LfdFileError(self) from exc
        try:
            self.dtype = numpy.dtype(byteorder + Ccp4Map._dtypes[mode])
        except KeyError as exc:
            msg = f'invalid {mode=}'
            raise LfdFileError(self, msg) from exc
        self.shape = ns, nr, nc
        self.start = nsstart, nrstart, ncstart
        self.cell_interval = nz, ny, nx
        self.cell_length = z_length, y_length, x_length
        self.cell_angle = alpha, beta, gamma
        self.map_src = maps, mapr, mapc
        if skew_matrix_flag != 0 and self.version < 20140:
            self.skew_translation = numpy.array([T1, T2, T3], numpy.float64)
            self.skew_matrix = numpy.array(
                [[S11, S12, S13], [S21, S22, S23], [S31, S32, S33]],
                numpy.float64,
            )  # .T?
        else:
            self.skew_translation = None
            self.skew_matrix = None
        if 0 <= nlabl <= 10:
            self.labels = [
                stripnull(lbl)
                for lbl in (L0, L1, L2, L3, L4, L5, L6, L7, L8, L9)[:nlabl]
            ]
        else:
            self.labels = []
        if nsymbt < 0:
            msg = f'invalid symbol table size: {nsymbt}'
            raise LfdFileError(self, msg)
        self.extended_header = self._fh.read(nsymbt)
        if len(self.extended_header) != nsymbt:
            msg = 'truncated extended header'
            raise LfdFileError(self, msg)
        self.symboltable = [
            stripnull(self.extended_header[i : i + 80])
            for i in range(0, nsymbt, 80)
        ]
        self.axes = 'ZYX'

    @override
    def asarray(self, *, memmap: bool = False, **kwargs: Any) -> NDArray[Any]:
        """Return volume data as NumPy array.

        Parameters:
            memmap:
                Use ``numpy.memmap`` to read array.

        """
        self._seek()
        return self._asarray(memmap=memmap, **kwargs)

    @override
    def _asarray(self, *, memmap: bool = False, **kwargs: Any) -> NDArray[Any]:
        """Return volume data as NumPy array."""
        assert self._fh is not None
        assert self.shape is not None
        assert self.dtype is not None
        # TODO: Reorder returned data according to map_src
        if memmap:
            return numpy.memmap(  # type: ignore[no-any-return, call-overload]
                self._fh,
                dtype=self.dtype,
                mode='r',
                offset=self._pos,
                shape=self.shape,
            )
        data = numpy.fromfile(self._fh, self.dtype, product(self.shape))
        return data.reshape(self.shape)

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image data to TIFF file."""
        tif.write(self.asarray(), **kwargs)

    @override
    def _str(self) -> str | None:
        """Return additional information about file."""
        return f'cell length: {self.cell_length}'


def ccp4map_write(
    filename: os.PathLike[Any] | str,
    data: ArrayLike,
    /,
    *,
    start: Sequence[int] = (0, 0, 0),
    cell_interval: Sequence[int] | None = None,
    cell_length: Sequence[float] | None = None,
    cell_angle: Sequence[int] = (90, 90, 90),
    map_src: Sequence[int] = (3, 2, 1),
    density: Sequence[float] | None = None,
    density_rms: int = 0,
    spacegroup: int = 1,
    origin: Sequence[float] = (0.0, 0.0, 0.0),
    version: int = 0,
    extended_header_type: bytes = b'',
    byteorder: Literal['<', '>'] | None = None,
    skew_matrix: ArrayLike | None = None,
    skew_translation: ArrayLike | None = None,
    symboltable: bytes = b'',
    labels: Sequence[bytes] = (b'Created by lfdfiles.py',),
) -> None:
    """Write 3D volume data to CCP4 MAP formatted file.

    Parameters:
        filename:
            Name of file to write.
        data:
            Volume data to write.
        start, cell_interval, cell_length, cell_angle, map_src, density, \
        density_rms, spacegroup, origin, version, extended_header_type, \
        byteorder, skew_matrix, skew_translation, symboltable, labels:
            See :py:class:`Ccp4Map`.

    By default, write a legacy CCP4 header.
    Set ``version`` to 20140 or later to write an MRC2014 header.

    Examples:
        >>> data = numpy.arange(1000000).reshape((100, 100, 100)).astype('f4')
        >>> ccp4map_write(TEMP / '_test.ccp4', data)
        >>> with Ccp4Map(TEMP / '_test.ccp4') as f:
        ...     assert numpy.array_equal(f.asarray(), data)
        ...

    """
    data = numpy.asarray(data)
    if data.ndim != 3:
        msg = f'{data.ndim=} != 3'
        raise ValueError(msg)
    if byteorder is None:
        byteorder = '<' if sys.byteorder == 'little' else '>'
    elif byteorder not in {'<', '>'}:
        msg = f'invalid {byteorder=!r}'  # type: ignore[unreachable]
        raise ValueError(msg)
    try:
        mode = {'i1': 0, 'i2': 1, 'f4': 2, 'c8': 4, 'u2': 6}[
            data.dtype.str[-2:]
        ]
    except KeyError as exc:
        msg = 'dtype not supported by MAP format'
        raise ValueError(msg) from exc
    if version != 0 and not 20140 <= version < 100000:
        msg = f'invalid {version=}'
        raise ValueError(msg)
    if mode == 6 and version == 0:
        msg = 'mode 6 requires an MRC2014 version'
        raise ValueError(msg)
    if version == 0 and (extended_header_type or any(origin)):
        msg = 'MRC2014 header fields require an MRC2014 version'
        raise ValueError(msg)
    if (
        version >= 20140
        and skew_matrix is not None
        and skew_translation is not None
    ):
        msg = 'legacy skew fields are not available in MRC2014 headers'
        raise ValueError(msg)
    if cell_interval is None:
        cell_interval = data.shape
    if cell_length is None:
        cell_length = data.shape  # ?
    if len(origin) != 3:
        msg = f'invalid {origin=!r}'
        raise ValueError(msg)
    if density is None:
        density = numpy.min(data), numpy.max(data), numpy.mean(data)
    if skew_matrix is None or skew_translation is None:
        skew_matrix_flag = 0
        S = numpy.zeros((3, 3))
        T = numpy.zeros(3)
    else:
        skew_matrix_flag = 1
        S = numpy.array(skew_matrix)
        T = numpy.array(skew_translation)
    assert S.shape == (3, 3)
    assert T.shape == (3,)
    labels = list(labels)[:10] if labels else []
    nlabl = len(labels)
    labels = [i[:79] for i in labels]
    labels.extend(b'' for _ in range(10 - nlabl))

    header = bytearray(
        struct.pack(
            byteorder + '3ii3i3i3f3f3i3fiii9f3f60x4s4sfi'
            '80s80s80s80s80s80s80s80s80s80s',
            data.shape[2],
            data.shape[1],
            data.shape[0],
            mode,
            start[2],
            start[1],
            start[0],
            cell_interval[2],
            cell_interval[1],
            cell_interval[0],
            cell_length[2],
            cell_length[1],
            cell_length[0],
            cell_angle[0],
            cell_angle[1],
            cell_angle[2],
            map_src[2],
            map_src[1],
            map_src[0],
            density[0],
            density[1],
            density[2],
            spacegroup,
            len(symboltable),
            skew_matrix_flag,
            S[0, 0],
            S[0, 1],
            S[0, 2],
            S[1, 0],
            S[1, 1],
            S[1, 2],
            S[2, 0],
            S[2, 1],
            S[2, 2],
            T[0],
            T[1],
            T[2],
            # extra,
            b'MAP ',
            {'<': b'DA\x00\x00', '>': b'\x11\x11\x00\x00'}[byteorder],
            density_rms,
            len(labels),
            labels[0],
            labels[1],
            labels[2],
            labels[3],
            labels[4],
            labels[5],
            labels[6],
            labels[7],
            labels[8],
            labels[9],
        )
    )
    if version >= 20140:
        struct.pack_into(
            byteorder + '4s', header, 104, extended_header_type[:4]
        )
        struct.pack_into(byteorder + 'i', header, 108, version)
        struct.pack_into(byteorder + '3f', header, 196, *origin)
    data = data.astype(data.dtype.newbyteorder(byteorder), copy=False)
    with open(filename, 'wb') as fh:
        fh.write(header)
        fh.write(symboltable)
        data.tofile(fh)


class Vaa3dRaw(LfdFile):
    """Vaa3D multi-channel volume data.

    Vaa3D RAW files contain 4D CZYX multi-channel volume data.

    The data is stored C-contiguously as uint8, uint16 or float32 in little
    or big-endian byte order, after a header defining data type, endianness,
    and shape.

    Parameters:
        filename:
            Name of file to read.

    Examples:
        >>> with Vaa3dRaw(DATA / 'vaa3d.v3draw') as f:
        ...     data = f.asarray()
        ...     f.totiff(TEMP / '_vaa3d.v3draw.tif')
        ...     print(f.shape, data[2, 100, 100, 100])
        ...
        (3, 181, 217, 181) 138

    """

    _filepattern = r'.*\.(v3draw|raw)$'
    _filesizemin = 24 + 1 + 2 + 4 * 2  # 2 byte format
    _figureargs: ClassVar[dict[str, Any]] = {'figsize': (8, 8)}

    @override
    def _init(self, **kwargs: Any) -> None:
        """Read header and validate file size."""
        assert self._fh is not None
        # read 2 byte format header
        header = self._fh.read(24 + 1 + 2 + 4 * 2)
        # first 24 bytes are 'raw_image_stack_by_hpeng'
        if not header.startswith(b'raw_image_stack_by_hpeng'):
            raise LfdFileError(self)
        # next byte is byte order
        byteorder = {b'B': '>', b'L': '<'}[header[24:25]]
        # next two bytes are data itemsize and dtype
        itemsize = struct.unpack_from(byteorder + 'h', header, 25)[0]
        self.dtype = numpy.dtype(
            byteorder + {1: 'u1', 2: 'u2', 4: 'f4'}[itemsize]
        )
        # next 8 or 16 bytes are data shape
        self.shape = struct.unpack_from(byteorder + 'hhhh', header, 27)[::-1]
        if self._filesize != len(header) + product(self.shape) * itemsize:
            # 4 byte format
            header += self._fh.read(8)
            self.shape = struct.unpack_from(byteorder + 'IIII', header, 27)
            self.shape = self.shape[::-1]
            if self._filesize != len(header) + product(self.shape) * itemsize:
                msg = 'file size mismatch'
                raise LfdFileError(self, msg)
        self.axes = 'CZYX'

    @override
    def _asarray(self, **kwargs: Any) -> NDArray[Any]:
        """Return data as array."""
        assert self._fh is not None
        assert self.dtype is not None
        assert self.shape is not None
        data = numpy.fromfile(self._fh, self.dtype)
        return data.reshape(self.shape)

    @override
    def _plot(self, figure: Figure, /, **kwargs: Any) -> None:
        """Display images stored in file."""
        data = self._asarray()
        imshow(
            data, figure=figure, title=self._filename, photometric='MINISBLACK'
        )

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write image data to TIFF file."""
        tif.write(self.asarray(), **kwargs)


def vaa3draw_write(
    filename: os.PathLike[Any] | str,
    data: ArrayLike,
    /,
    *,
    byteorder: Literal['>', '<'] | None = None,
    twobytes: bool = False,
) -> None:
    """Write data to Vaa3D RAW binary file(s).

    Refer to :py:class:`Vaa3dRaw` for the v3draw file format.

    Parameters:
        filename:
            Name of file to write.
        data:
            Data to write.
            Must be of type uint8, uint16, or float32 with
            up to 5 dimensions ordered 'TCZYX'.
            Time points are stored in separate files.
        byteorder:
            Byte order of data in file.
        twobytes:
            Store data shape as int16 if ``True``, else uint32 (default).

    Examples:
        >>> data = (
        ...     numpy.arange(1000000)
        ...     .reshape((10, 10, 100, 100))
        ...     .astype('uint16')
        ... )
        >>> vaa3draw_write(TEMP / '_test.v3draw', data, byteorder='<')
        >>> with Vaa3dRaw(TEMP / '_test.v3draw') as f:
        ...     assert numpy.array_equal(f.asarray(), data)
        ...

    """
    data = numpy.array(data, order='C', ndmin=5, copy=False)
    if data.dtype.char not in 'BHf':
        msg = f'invalid {data.dtype=}'
        raise ValueError(msg)
    if data.ndim != 5:
        msg = f'{data.ndim=} != 5'
        raise ValueError(msg)
    if byteorder is None:
        byteorder = '<' if sys.byteorder == 'little' else '>'
    elif byteorder not in {'>', '<'}:
        msg = f'invalid {byteorder=!r}'  # type: ignore[unreachable]
        raise ValueError(msg)
    assert byteorder is not None  # for mypy
    itemsize = {'B': 1, 'H': 2, 'f': 4}[data.dtype.char]
    dtype = byteorder + {1: 'u1', 2: 'u2', 4: 'f4'}[itemsize]
    header = b'raw_image_stack_by_hpeng'
    header += {'<': b'L', '>': b'B'}[byteorder]
    header += struct.pack(
        byteorder + ['hIIII', 'hhhhh'][bool(twobytes)],
        itemsize,
        *data.shape[:0:-1],
    )
    if data.shape[0] > 1:
        fmt = f'%s.t{{t:0{int(math.log10(data.shape[0]) + 1)}}}%s'
        filenamefmt = fmt % os.path.splitext(filename)

    else:
        filenamefmt = str(filename)
    for t in range(data.shape[0]):
        with open(filenamefmt.format(t=t), 'wb') as fh:
            fh.write(header)
            data[t].astype(dtype, copy=False).tofile(fh)


class VoxxMap(LfdFile):
    """Voxx color palette.

    Voxx map files contain a single RGBA color palette, stored as 256x4
    whitespace separated integers (0..255) in an ASCII file.

    Parameters:
        filename:
            Name of file to open.

    Examples:
        >>> with VoxxMap(DATA / 'voxx.map') as f:
        ...     data = f.asarray()
        ...     f.totiff(TEMP / '_voxx.map.tif')
        ...     print(f.shape, data[100])
        ...
        (256, 4) [255 227 155 237]

    """

    _filemode = 'r'
    _fileencoding = 'latin-1'
    _filepattern = r'.*\.map$'
    _figureargs: ClassVar[dict[str, Any]] = {'figsize': (6, 1)}

    @override
    def _init(self, **kwargs: Any) -> None:
        """Verify file starts with numbers."""
        assert self._fh is not None
        try:
            for i in self._fh.read(32).strip().split():
                if 0 <= int(i) <= 255:
                    continue
                msg = 'number out of range'
                raise ValueError(msg)  # noqa: TRY301
        except Exception as exc:
            raise LfdFileError(self) from exc
        self.shape = 256, 4
        self.dtype = numpy.dtype(numpy.uint8)
        self.axes = 'XS'

    @override
    def _asarray(self, **kwargs: Any) -> NDArray[numpy.uint8]:
        """Return palette data as uint8 array of shape (256, 4)."""
        assert self._fh is not None
        assert self.shape is not None
        assert self.dtype is not None
        self._fh.seek(0)
        data = numpy.fromfile(self._fh, numpy.uint8, 1024, sep=' ')
        return data.reshape((256, 4))

    @override
    def _plot(self, figure: Figure, /, **kwargs: Any) -> None:
        """Display palette stored in file."""
        pal = self.asarray().reshape((1, 256, -1))
        ax = figure.add_subplot(1, 1, 1)
        ax.set_title(self._filename)
        ax.yaxis.set_visible(False)
        ax.imshow(pal, aspect=20, origin='lower', interpolation='nearest')

    @override
    def _totiff(self, tif: TiffWriter, /, **kwargs: Any) -> None:
        """Write palette to TIFF file."""
        kwargs.update(photometric='rgb', planarconfig='contig')
        data = numpy.expand_dims(self.asarray(), axis=0)
        tif.write(data, **kwargs)


def voxxmap_write(
    filename: os.PathLike[Any] | str,
    data: ArrayLike,
    /,
) -> None:
    """Write data to Voxx map file(s).

    Refer to :py:class:`VoxxMap` for the Voxx map format.

    Parameters:
        filename:
            Name of file to write.
        data:
            Data to write.
            Must be of shape (256, 4) and type uint8.

    Examples:
        >>> data = numpy.repeat(numpy.arange(256, dtype='uint8'), 4).reshape(
        ...     (-1, 4)
        ... )
        >>> voxxmap_write(TEMP / '_test_vox.map', data)
        >>> with VoxxMap(TEMP / '_test_vox.map') as f:
        ...     assert numpy.array_equal(f.asarray(), data)
        ...

    """
    data = numpy.array(data, copy=False)
    if data.dtype.char != 'B' or data.shape != (256, 4):
        msg = 'not a 256x4 uint8 array'
        raise ValueError(msg)
    numpy.savetxt(filename, data, fmt='%.0f')


def convert2tiff(
    files: str | os.PathLike[Any] | Sequence[str | os.PathLike[Any]],
    /,
    *,
    verbose: bool = True,
    skip: Sequence[type[LfdFile]] | None = None,
    **kwargs: Any,
) -> None:
    """Convert image data from LfdFile(s) to TIFF files.

    Parameters:
        files:
            Files to convert to TIFF.
        verbose:
            Print conversion status.
        skip:
            File types not to use for conversion.
            Defaults to SimfcsBin, SimfcsRaw, SimfcsCyl, FliezI16.

    Examples:
        >>> convert2tiff(DATA / 'flimfast.flif', verbose=False)

    """
    if skip is None:
        skip = SimfcsBin, SimfcsRaw, SimfcsCyl, FliezI16

    registry = [
        cls
        for cls in LfdFile._registry
        if cls not in skip and cls._totiff != LfdFile._totiff
    ]
    for file in LfdFileSequence(files, imread=LfdFile):
        if verbose:
            print(file, end=' - ')
            sys.stdout.flush()
        for cls in registry:
            try:
                with cls(file, validate=True) as fh:
                    fh.totiff(**kwargs)
                if verbose:
                    print(cls.__name__)
                break
            except LfdFileError:
                pass
            except Exception as exc:
                if verbose:
                    print(exc, end=' - ')
        else:
            if verbose:
                print('failed')
            continue
        registry.remove(cls)
        registry.insert(0, cls)


def uleb128(leb: bytes, /) -> tuple[int, int]:
    """Return little-endian base 128 decoded integer."""
    i = 0
    shift = 0
    value = 0
    for b in leb:
        i += 1
        value += (b & 0x7F) << shift
        if b >> 7 == 0:
            break
        shift += 7
    return value, i


def read_record(
    meta: dict[str, Any],
    fields: dict[str, str],
    fh: Any,
    /,
    *,
    byteorder: Literal['>', '<'] = '<',
) -> int:
    """Read record from file and add fields to meta."""
    size = 0
    for fmt in fields.values():
        size += struct.calcsize(fmt)
    data = fh.read(size)
    offset = 0
    for name, fmt in fields.items():
        value = struct.unpack_from(byteorder + fmt, data, offset)
        if not fmt[0].isnumeric() and len(value) == 1:
            value = value[0]
        meta[name] = value
        offset += struct.calcsize(fmt)
    return size


def determine_shape(
    shape: tuple[int, ...],
    dtype: DTypeLike | None,
    size: int,
    /,
    *,
    validate: bool = True,
    exception: type[Exception] = LfdFileError,
) -> tuple[int, ...]:
    """Validate and return array shape from dtype and data size.

    Parameters:
        shape:
            Shape of array. One shape dimension can be -1. In this case,
            the value is inferred from size and remaining dimensions.
        dtype:
            Datatype of array.
        size:
            Size of array data in bytes.
        validate:
            ``size`` must exactly match ``shape`` and ``dtype``.

    Examples:
        >>> determine_shape((-1, 2, 2), 'uint16', 16)
        (2, 2, 2)

    """
    dtype = numpy.dtype(dtype)
    undetermined = len([i for i in shape if i < 0])
    if undetermined > 1:
        msg = f'invalid {shape=}'
        raise ValueError(msg)
    if size < 0:
        msg = f'invalid {size=}'
        raise ValueError(msg)
    if undetermined:
        count = int(size // dtype.itemsize)
    else:
        count = product(shape)
        if count * dtype.itemsize > size:
            msg = 'file is too small'
            raise exception(msg)
    if validate and count * dtype.itemsize != size:
        msg = 'file size mismatch'
        raise exception(msg)
    if undetermined:
        t = count // product(i for i in shape if i > 0)
        shape = tuple((i if i > 0 else t) for i in shape)
    return shape


def indent(*args: str) -> str:
    """Return joined string representations of objects with indented lines."""
    text = '\n'.join(str(arg) for arg in args)
    return '\n'.join(
        ('  ' + line if line else line) for line in text.splitlines() if line
    )[2:]


def format_dict(
    adict: dict[str, Any],
    /,
    *,
    prefix: str = '',
    indent: str = '  ',
    bullets: tuple[str, str] = ('', ''),
    excludes: Sequence[str] = ('_',),
    linelen: int = 79,
    trim: int = 0,
) -> str:
    """Return pretty-print of nested dictionary."""
    result = []
    for item in sorted(adict.items(), key=lambda x: str(x[0]).lower()):
        k, v = item
        if any(k.startswith(e) for e in excludes):
            continue
        if isinstance(v, dict):
            v = '\n' + format_dict(
                v, prefix=prefix + indent, excludes=excludes, trim=0
            )
            result.append(f'{prefix}{bullets[1]}{k}: {v}')
        else:
            result.append((f'{prefix}{bullets[0]}{k}: {v}')[:linelen].rstrip())
    if trim > 0:
        result[0] = result[0][trim:]
    return '\n'.join(result)


def stripnull(string: bytes) -> bytes:
    r"""Return byte string truncated at first null character.

    Use to clean NULL terminated C strings.

    >>> stripnull(b'bytes\x00\x00b')
    b'bytes'

    """
    i = string.find(b'\x00')
    return string if i < 0 else string[:i]


def bytes2str(
    b: bytes, /, encoding: str | None = None, errors: str = 'strict'
) -> str:
    """Return Unicode string from encoded bytes up to first NULL character."""
    if encoding is None or '16' not in encoding:
        i = b.find(b'\x00')
        if i >= 0:
            b = b[:i]
    else:
        # utf-16
        i = b.find(b'\x00\x00')
        if i >= 0:
            b = b[: i + i % 2]

    try:
        return b.decode('utf-8' if encoding is None else encoding, errors)
    except UnicodeDecodeError:
        if encoding is not None:
            raise
        return b.decode('cp1252', errors)


def logger() -> logging.Logger:
    """Return logger for lfdfiles module."""
    return logging.getLogger('lfdfiles')


def main() -> None:
    """Run command line interface."""
    import click

    @click.group()
    @click.version_option(version=__version__)
    def cli() -> None:
        pass

    @cli.command(help='Convert files to TIFF.')
    # @click.option(
    #     '--format',
    #     default='tiff',
    #     help='Output file format.',
    #     type=click.Choice(['tiff']),
    # )
    @click.option(
        '--compress',
        default=0,
        help='Zlib compression level.',
        type=click.IntRange(0, 10, clamp=False),
    )
    @click.argument('files', nargs=-1, type=click.Path(dir_okay=False))
    def convert(compress: int, files: Any) -> None:
        if not files:
            files = askopenfilename(
                title='Select LFD file(s)',
                multiple=True,
                filetypes=[('All files', '*')],
            )
        if files:
            if compress:
                convert2tiff(
                    files,
                    compression='zlib',
                    compressionargs={'level': compress},
                )
            else:
                convert2tiff(files)

    @cli.command(help='View data in file.')
    @click.argument('files', nargs=-1, type=click.Path(dir_okay=False))
    def view(files: Any) -> None:
        if not files:
            files = askopenfilename(
                title='Select LFD file(s)', filetypes=[('All files', '*')]
            )
        if files:
            if isinstance(files, tuple | list):
                files = files[0]
            with LfdFile(files) as fh:
                print(fh)
                fh.show()

    if len(sys.argv) == 1:
        sys.argv.append('view')
    elif len(sys.argv) == 2 and os.path.isfile(sys.argv[1]):
        sys.argv.append(sys.argv[1])
        sys.argv[1] = 'view'

    cli(prog_name='lfdfiles')


# sort registry by probe priority (generic formats last)
LfdFile._registry.sort(key=lambda cls: cls._probe_priority)

FILE_EXTENSIONS = {
    '.bhz': SimfcsBhz,
    '.ref': SimfcsRef,
    '.r64': SimfcsR64,
    '.b64': SimfcsB64,
    '.b&h': SimfcsBh,
    '.i64': SimfcsI64,
    '.z64': SimfcsZ64,
    '.cyl': SimfcsCyl,
    '.ifli': VistaIfli,
    '.iss-tdflim': VistaTdflim,
    '.tdflim': VistaTdflim,
    '.vpl': SimfcsVpl,
    '.vpp': SimfcsVpp,
    '.ifi': VistaIfi,
    '.ccp4': Ccp4Map,
    '.flif': FlimfastFlif,
    '.v3draw': Vaa3dRaw,
}
"""Supported LFD file extensions."""

if __name__ == '__main__':
    main()

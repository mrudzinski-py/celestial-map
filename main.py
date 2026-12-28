"""
Python Celestial Map
Nearly all-sky equatorial chart showing stars, constellations, deep sky objects,
the Sun, Moon, planets, and celestial reference lines.
Built with Skyfield, Astropy, NumPy, Pandas, Matplotlib, and Cartopy.
"""

# ============================================================
# Imports
# ============================================================


from skyfield.api import (
    Star,
    load,
    load_constellation_names,
    load_constellation_map,
    position_of_radec,
)
from skyfield import almanac
from skyfield.framelib import ecliptic_frame
from skyfield.magnitudelib import planetary_magnitude
from skyfield.units import Angle
from skyfield.errors import EphemerisRangeError

from dataclasses import dataclass

from astropy import units as u
from astropy.coordinates import SkyCoord, BarycentricMeanEcliptic

from pathlib import Path
from PIL import Image

import numpy as np
import math
import pandas as pd

import sys
import re

import tkinter as tk
import matplotlib as mpl

mpl.use("TkAgg")

from matplotlib import (
    pyplot as plt,
    ticker as mticker,
    path as mpath,
)

from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.transforms import Affine2D

import cartopy.crs as ccrs

# ============================================================
# Constants and paths
# ============================================================


SUN_MAG = -26.7
SUN_DIAMETER = 1392000  # kilometers

SYNODIC_MONTH = 29.53059

MOON_MAG_BASE = -12.73
MOON_MAG_LINEAR = 1.49
MOON_MAG_QUARTIC = 0.043
MOON_DIAMETER = 3474.8  # kilometers

PLATE_CARREE = ccrs.PlateCarree()

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
DATA_DIR = ASSETS_DIR / "data"

MILKY_WAY_FILE = DATA_DIR / "milky_way.txt"
LABELS_FILE = DATA_DIR / "const_label_positions.txt"
BOUNDARIES_FILE = DATA_DIR / "const_boundaries.txt"
DSO_FILE = DATA_DIR / "deep_sky_objects.txt"
YBSC_FILE = DATA_DIR / "bsc5.dat"
LINES_FILE = DATA_DIR / "ConstellationLines.dat"

CONSTELLATION_NAMES = dict(load_constellation_names())
CONSTELLATION_AT = load_constellation_map()

PLANETS = [
    ("Mercury", "#A8A8A8", "☿", 17, 4879),
    ("Venus", "#FFC74A", "♀", 16, 12104),
    ("Mars", "#C1440E", "♂", 15, 6792),
    ("Jupiter", "#BC9B6A", "♃", 14, 142984),
    ("Saturn", "#E4D796", "♄", 13, 120536),
    ("Uranus", "#4B9CD3", "⛢", 12, 51118),
    ("Neptune", "#2B65EC", "♆", 11, 49528),
]


# ============================================================
# Data classes
# ============================================================


class DataError(Exception):
    """Raised when required celestial map data is invalid."""


@dataclass
class SunData:
    ra: Angle
    dec: Angle

    ra_formatted: str
    dec_formatted: str

    ra_antisolar: float

    magnitude_formatted: str
    distance_formatted: str
    diameter_formatted: str
    constellation: str


@dataclass
class MoonData:
    ra: Angle
    dec: Angle

    ra_formatted: str
    dec_formatted: str

    elongation_formatted: str
    magnitude_formatted: str
    phase_angle_formatted: str
    illumination_formatted: str
    distance_formatted: str
    diameter_formatted: str
    age_formatted: str
    phase_name: str
    constellation: str

    rotation_angle: float
    phase: float
    phase_index: int


@dataclass
class PlanetData:
    name: str
    symbol: str
    color: str

    ra: Angle
    dec: Angle

    ra_formatted: str
    dec_formatted: str

    elongation_formatted: str
    magnitude: float
    magnitude_formatted: str
    phase_angle_formatted: str
    illumination_formatted: str
    distance_formatted: str
    diameter_formatted: str

    direction: str
    constellation: str

    planet_order: int
    text_order: int
    box_alpha: float


# ============================================================
# Astronomy utilities
# ============================================================


def format_radec(ra, dec):
    total_ra_minutes = ra.hours * 60
    hrs = int(total_ra_minutes // 60)
    ra_minutes = total_ra_minutes - hrs * 60

    if ra_minutes >= 59.95:
        hrs = (hrs + 1) % 24
        ra_minutes = 0.0

    ra_str = f"{hrs:02d}h {ra_minutes:04.1f}m"

    dec_value = dec.degrees
    sign = "+" if dec_value >= 0 else "-"
    abs_dec = abs(dec_value)

    deg = int(abs_dec)
    dec_minutes = (abs_dec - deg) * 60

    if dec_minutes >= 59.5:
        deg += 1
        dec_minutes = 0.0

    dec_str = f"{sign}{deg:02d}° {dec_minutes:02.0f}'"

    return ra_str, dec_str


def get_elongation_and_direction(apparent_sun, apparent_object):
    elongation = apparent_sun.separation_from(apparent_object)

    _, lon_sun, _ = apparent_sun.frame_latlon(ecliptic_frame)
    _, lon_object, _ = apparent_object.frame_latlon(ecliptic_frame)

    delta = (lon_object.degrees - lon_sun.degrees + 180) % 360 - 180

    direction = "E" if delta > 0 else "W"

    return elongation.degrees, direction


def get_constellation(ra: Angle, dec: Angle) -> str:
    abbreviation = CONSTELLATION_AT(position_of_radec(ra.hours, dec.degrees))
    return CONSTELLATION_NAMES[abbreviation]


# ============================================================
# Get Sun and Moon data
# ============================================================


def get_sun_data(earth, sun, t, J2000) -> SunData:

    # Position
    astrometric = earth.at(t).observe(sun)
    ra, dec, distance = astrometric.radec(J2000)
    ra_formatted, dec_formatted = format_radec(ra, dec)

    # Antisolar RA: approximate midnight meridian reference
    ra_antisolar = (ra.degrees + 180) % 360

    # Magnitude
    magnitude_formatted = f"{SUN_MAG:+.1f}"

    # Distance
    distance_formatted = f"{distance.au:.3f}"

    # Diameter
    angular_diameter = Angle(
        radians=2 * np.arcsin(SUN_DIAMETER / (2 * distance.km))
    )
    arcseconds_value = angular_diameter.arcseconds()
    total_seconds = round(arcseconds_value, 1)
    minutes = int(total_seconds // 60)
    seconds = total_seconds - minutes * 60
    diameter_formatted = f"{minutes}' {seconds:.1f}\""

    # Constellation
    constellation = get_constellation(ra, dec)

    return SunData(
        ra=ra,
        dec=dec,
        ra_antisolar=ra_antisolar,
        ra_formatted=ra_formatted,
        dec_formatted=dec_formatted,
        magnitude_formatted=magnitude_formatted,
        distance_formatted=distance_formatted,
        diameter_formatted=diameter_formatted,
        constellation=constellation,
    )


def get_moon_bright_limb_angle(apparent_moon, apparent_sun):

    # Position angle of the Moon's bright limb, in degrees.
    # Measured from celestial north toward celestial east.
    # Range: 0 ... 360 degrees.

    moon_ra, moon_dec, _ = apparent_moon.radec()
    sun_ra, sun_dec, _ = apparent_sun.radec()

    ra_m = math.radians(moon_ra.hours * 15.0)
    dec_m = math.radians(moon_dec.degrees)

    ra_s = math.radians(sun_ra.hours * 15.0)
    dec_s = math.radians(sun_dec.degrees)

    delta_ra = ra_s - ra_m

    y = math.cos(dec_s) * math.sin(delta_ra)

    x = math.sin(dec_s) * math.cos(dec_m) - math.cos(dec_s) * math.sin(
        dec_m
    ) * math.cos(delta_ra)

    angle = math.degrees(math.atan2(y, x))

    return angle % 360.0


def get_moon_data(eph, earth, sun, moon, t, J2000) -> MoonData:

    earth_at_t = earth.at(t)
    moon_at_t = moon.at(t)

    # Position
    astrometric_moon = earth_at_t.observe(moon)
    astrometric_sun = earth_at_t.observe(sun)
    ra, dec, distance = astrometric_moon.radec(J2000)

    ra_formatted, dec_formatted = format_radec(ra, dec)

    # Elongation
    apparent_sun = astrometric_sun.apparent()
    apparent_moon = astrometric_moon.apparent()
    elongation, direction = get_elongation_and_direction(
        apparent_sun, apparent_moon
    )

    elongation_formatted = f"{elongation:.1f}° {direction}"

    # Phase angle / magnitude (Meeus formula)
    moon_to_earth = moon_at_t.observe(earth)
    moon_to_sun = moon_at_t.observe(sun)

    earth_vector = moon_to_earth.position.au
    sun_vector = moon_to_sun.position.au

    earth_norm = np.linalg.norm(earth_vector, axis=0)
    sun_norm = np.linalg.norm(sun_vector, axis=0)

    cos_i = np.sum(earth_vector * sun_vector, axis=0) / (earth_norm * sun_norm)

    cos_i = np.clip(cos_i, -1.0, 1.0)

    phase_angle = np.degrees(np.arccos(cos_i))
    psi = math.radians(phase_angle)

    phase_angle_formatted = f"{phase_angle:.1f}°"

    magnitude = (
        MOON_MAG_BASE + MOON_MAG_LINEAR * psi + MOON_MAG_QUARTIC * psi**4
    )

    # Distance
    distance_km = int(distance.km)
    distance_formatted = f"{distance_km:,}"

    # Diameter
    angular_diameter = Angle(
        radians=2 * np.arcsin(MOON_DIAMETER / (2 * distance.km))
    )
    arcseconds_value = angular_diameter.arcseconds()
    total_seconds = round(arcseconds_value, 1)
    minutes = int(total_seconds // 60)
    seconds = total_seconds - minutes * 60

    diameter_formatted = f"{minutes}' {seconds:.1f}\""

    # Constellation
    constellation = get_constellation(ra, dec)

    # Lunar phase
    phase = almanac.moon_phase(eph, t).degrees

    # Select the corresponding lunar phase image.
    phase_index = int((phase // 10) * 10)

    # Approximate lunar age derived from the Moon's
    # ecliptic longitude relative to the Sun.
    age = SYNODIC_MONTH * phase / 360.0
    age_formatted = f"{age:.1f}"

    # The magnitude approximate estimate (omitted near new moon).
    if phase < 10 or phase >= 350:
        magnitude_formatted = "n/a"
    else:
        magnitude_formatted = f"{magnitude:+.1f}"

    # Illumination
    fraction = apparent_moon.fraction_illuminated(sun)
    illumination_formatted = f"{fraction * 100:.1f}%"

    # Lunar phase name
    if phase < 10 or phase >= 350:
        phase_name = "New Moon"
    elif phase < 80:
        phase_name = "Waxing Crescent"
    elif phase <= 100:
        phase_name = "First Quarter"
    elif phase < 170:
        phase_name = "Waxing Gibbous"
    elif phase <= 190:
        phase_name = "Full Moon"
    elif phase < 260:
        phase_name = "Waning Gibbous"
    elif phase <= 280:
        phase_name = "Third Quarter"
    else:
        phase_name = "Waning Crescent"

    rotation_angle = get_moon_bright_limb_angle(apparent_moon, apparent_sun)

    return MoonData(
        ra=ra,
        dec=dec,
        ra_formatted=ra_formatted,
        dec_formatted=dec_formatted,
        elongation_formatted=elongation_formatted,
        magnitude_formatted=magnitude_formatted,
        phase_angle_formatted=phase_angle_formatted,
        illumination_formatted=illumination_formatted,
        rotation_angle=rotation_angle,
        distance_formatted=distance_formatted,
        diameter_formatted=diameter_formatted,
        age_formatted=age_formatted,
        constellation=constellation,
        phase_name=phase_name,
        phase_index=phase_index,
        phase=phase,
    )


# ============================================================
# Catalog and data loading
# ============================================================


def load_bsc5(filename):
    """Load the Yale Bright Star Catalogue (BSC5) fixed-width ASCII file."""
    colspecs = [
        (0, 4),  # HR
        (75, 77),  # RA hours J2000
        (77, 79),  # RA minutes
        (79, 83),  # RA seconds
        (83, 84),  # Dec sign
        (84, 86),  # Dec degrees
        (86, 88),  # Dec minutes
        (88, 90),  # Dec seconds
        (102, 107),  # V magnitude
        (127, 147),  # spectral type
        (148, 154),  # proper motion RA
        (154, 160),  # proper motion Dec
    ]
    names = [
        "hr",
        "ra_h",
        "ra_m",
        "ra_s",
        "dec_sign",
        "dec_d",
        "dec_m",
        "dec_s",
        "magnitude",
        "spectral_type",
        "pm_ra",
        "pm_dec",
    ]

    try:
        df = pd.read_fwf(filename, colspecs=colspecs, names=names)
    except FileNotFoundError:
        raise DataError(f"Catalog file '{filename}' not found.")
    except OSError as e:
        raise DataError(f"Could not read '{filename}': {e}") from e

    # Safely coerce numeric columns so corrupted text becomes NaN instead of crashing
    numeric_cols = [
        "hr",
        "ra_h",
        "ra_m",
        "ra_s",
        "dec_d",
        "dec_m",
        "dec_s",
        "magnitude",
        "pm_ra",
        "pm_dec",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop entries with missing HR numbers, coordinates, or magnitudes (e.g., blank BSC5 entries)
    required_cols = [
        "hr",
        "ra_h",
        "ra_m",
        "ra_s",
        "dec_d",
        "dec_m",
        "dec_s",
        "magnitude",
    ]

    original_count = len(df)

    df = df.dropna(subset=required_cols).copy()

    discarded_count = original_count - len(df)

    if discarded_count:
        print()
        print(f"Catalog: {discarded_count} incomplete records excluded.")

    if df.empty:
        raise DataError(f"No valid star records found in '{filename}'.")

    valid_hr = (
        np.isfinite(df["hr"]) & (df["hr"] % 1 == 0) & df["hr"].between(1, 9110)
    )

    if not valid_hr.all():
        raise DataError(f"Invalid HR numbers in '{filename}'.")
    df["hr"] = df["hr"].astype(int)

    # J2000 RA & Dec
    df["ra_hours"] = df["ra_h"] + df["ra_m"] / 60.0 + df["ra_s"] / 3600.0
    df["dec_degrees"] = df["dec_d"] + df["dec_m"] / 60.0 + df["dec_s"] / 3600.0

    if not df["dec_sign"].isin(["+", "-"]).all():
        raise DataError(f"Invalid declination signs in '{filename}'.")
    df.loc[df["dec_sign"] == "-", "dec_degrees"] *= -1

    # Validate coordinates
    valid_coordinates = (
        df["ra_hours"].ge(0)
        & df["ra_hours"].lt(24)
        & df["dec_degrees"].between(-90, 90)
    )
    if not valid_coordinates.all():
        raise DataError(f"Invalid star coordinates in '{filename}'.")

    # Check for duplicate HR numbers
    if df["hr"].duplicated().any():
        raise DataError(f"Duplicate HR numbers in '{filename}'.")

    # Proper motion in milliarcseconds per year
    df["ra_mas_per_year"] = df["pm_ra"].fillna(0.0) * 1000.0
    df["dec_mas_per_year"] = df["pm_dec"].fillna(0.0) * 1000.0

    # BSC5 J2000 coordinates use epoch J2000
    df["epoch_year"] = 2000.0

    return df.set_index("hr")


def load_constellation_lines(filename, bsc5):
    lines = []

    try:
        with open(filename, encoding="utf-8") as file:
            for line_num, raw_line in enumerate(file, start=1):
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue

                try:
                    columns = line.split()
                    constellation = columns[0]
                    count = int(columns[1])
                    hr_numbers = [int(hr) for hr in columns[2:]]
                except (IndexError, ValueError) as exc:
                    raise DataError(
                        f"'{filename}':{line_num}: invalid format"
                    ) from exc

                if len(hr_numbers) != count:
                    raise DataError(
                        f"'{filename}':{line_num} ({constellation}): "
                        f"expected {count} stars, found {len(hr_numbers)}"
                    )

                try:
                    coords = bsc5.loc[hr_numbers]
                except KeyError as exc:
                    raise DataError(
                        f"'{filename}':{line_num} ({constellation}): "
                        f"HR ID not found in catalog: {exc}"
                    ) from exc

                lines.append(
                    (
                        constellation,
                        coords["ra_hours"].to_numpy(),
                        coords["dec_degrees"].to_numpy(),
                    )
                )

    except FileNotFoundError:
        raise DataError(f"'{filename}' not found.")
    except OSError as exc:
        raise DataError(f"Could not read '{filename}': {exc}") from exc

    if not lines:
        raise DataError(f"No constellation lines found in '{filename}'.")

    return lines


# ============================================================
# Plotting
# ============================================================


def plot_milky_way(ax):

    filename = MILKY_WAY_FILE
    milky_color = "#808080"

    segments = []
    segment = []

    try:
        with open(filename, encoding="utf-8") as f:
            for line_num, raw_line in enumerate(f, start=1):
                line = raw_line.strip()

                if not line or line.startswith("#"):
                    if segment:
                        segments.append(segment)
                        segment = []
                    continue

                try:
                    ra, dec = map(float, line.split())
                except ValueError as exc:
                    raise DataError(
                        f"'{filename}':{line_num}: "
                        "Invalid Milky Way coordinates"
                    ) from exc

                if not (0 <= ra <= 24 and -90 <= dec <= 90):
                    raise DataError(
                        f"'{filename}':{line_num}: " "Coordinates out of range"
                    )

                segment.append((-15 * ra, dec))

        if segment:
            segments.append(segment)

    except FileNotFoundError as exc:
        raise DataError(f"'{filename}' not found.") from exc
    except UnicodeDecodeError as exc:
        raise DataError(f"'{filename}' is not valid UTF-8 text.") from exc
    except OSError as exc:
        raise DataError(f"Could not read '{filename}': {exc}") from exc

    if not segments:
        raise DataError(f"No valid Milky Way data found in '{filename}'.")

    for index, segment in enumerate(segments):

        if len(segment) < 3:
            raise DataError(
                f"'{filename}': polygon {index + 1} "
                "contains fewer than 3 points."
            )

    for index, segment in enumerate(segments):
        x, y = zip(*segment)

        # The final polygon represents the dark nebula mask.
        is_mask = index == len(segments) - 1

        ax.fill(
            x,
            y,
            color="#001f33" if is_mask else milky_color,
            alpha=1.0 if is_mask else 0.095,
            zorder=2 if is_mask else 1,
            transform=PLATE_CARREE,
        )


def plot_reference_lines(ax, t, ts, earth, sun):
    label_box = dict(
        facecolor="#01274c",
        edgecolor="none",
        alpha=0.3,
        pad=0,
    )

    # Celestial equator
    ax.axhline(
        0,
        color="#f43605",
        linewidth=0.75,
        zorder=6,
        alpha=1.0,
        label="Equator",
    )

    # Ecliptic
    ecliptic_color = "#32cd32"
    ecliptic_longitudes = np.linspace(0.01, 360.0, 100) * u.deg
    ecliptic_latitudes = np.zeros(100) * u.deg

    ecliptic_coords = SkyCoord(
        lon=ecliptic_longitudes,
        lat=ecliptic_latitudes,
        frame=BarycentricMeanEcliptic(equinox="J2000"),
    )

    equatorial_coords = ecliptic_coords.transform_to("icrs")

    ax.plot(
        -equatorial_coords.ra.deg,
        equatorial_coords.dec.deg,
        color=ecliptic_color,
        linewidth=0.5,
        zorder=4,
        label="Ecliptic",
        transform=PLATE_CARREE,
    )
    ecliptic_poles = [
        (18.0, 66.5607, "NEP", -1, "top"),
        (6.0, -66.5607, "SEP", 1, "bottom"),
    ]

    for x, y, label, dy, va in ecliptic_poles:

        x *= -15

        ax.plot(
            x,
            y,
            marker="+",
            mfc="None",
            ms=7,
            mec=ecliptic_color,
            mew=0.5,
            zorder=4,
            transform=PLATE_CARREE,
        )

        ax.text(
            x,
            y + dy,
            label,
            fontsize=8,
            color=ecliptic_color,
            ha="center",
            va=va,
            alpha=1.0,
            zorder=4,
            bbox=label_box,
            transform=PLATE_CARREE,
        )

    # Ecliptic monthly ticks
    tick_length = 1.0  # degrees
    tangent_offset = 0.5  # degrees

    for month in range(1, 13):
        eclt = ts.utc(t.utc.year, month, 1)

        astrometric = earth.at(eclt).observe(sun)
        sunra, sundec, _ = astrometric.radec()

        sun_equatorial = SkyCoord(
            ra=sunra.degrees * u.deg,
            dec=sundec.degrees * u.deg,
            frame="icrs",
        )

        sun_ecliptic = sun_equatorial.transform_to(
            BarycentricMeanEcliptic(equinox="J2000")
        )

        sun_lon = sun_ecliptic.lon

        ecl_center = SkyCoord(
            lon=sun_lon,
            lat=0 * u.deg,
            frame=BarycentricMeanEcliptic(equinox="J2000"),
        ).transform_to("icrs")

        ecl1 = SkyCoord(
            lon=sun_lon - tangent_offset * u.deg,
            lat=0 * u.deg,
            frame=BarycentricMeanEcliptic(equinox="J2000"),
        ).transform_to("icrs")

        ecl2 = SkyCoord(
            lon=sun_lon + tangent_offset * u.deg,
            lat=0 * u.deg,
            frame=BarycentricMeanEcliptic(equinox="J2000"),
        ).transform_to("icrs")

        x = -ecl_center.ra.deg
        y = ecl_center.dec.deg

        delta_ra = ((ecl2.ra.deg - ecl1.ra.deg + 180) % 360) - 180

        dx = -delta_ra
        dy = ecl2.dec.deg - ecl1.dec.deg

        # Unit normal
        L = np.hypot(dx, dy)
        nx = -dy / L
        ny = dx / L

        ax.plot(
            [x - nx * tick_length / 2, x + nx * tick_length / 2],
            [y - ny * tick_length / 2, y + ny * tick_length / 2],
            color=ecliptic_color,
            lw=0.8,
            zorder=4,
            transform=PLATE_CARREE,
        )

        transform = PLATE_CARREE._as_mpl_transform(ax)

        p1 = transform.transform((-ecl1.ra.deg, ecl1.dec.deg))

        p2 = transform.transform((-ecl2.ra.deg, ecl2.dec.deg))

        angle = np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0]))

        offset = 2.5

        ax.text(
            x + nx * offset,
            y + ny * offset,
            f"{month}/1",
            rotation=angle - 180,
            rotation_mode="anchor",
            ha="center",
            va="center",
            color=ecliptic_color,
            fontsize=8,
            zorder=4,
            transform=PLATE_CARREE,
        )

    # Galactic_equator
    galactic_color = "#6495ed"

    # Generate coordinates across the galactic plane
    l_coords = np.linspace(-243.0, 116.5, 500) * u.deg
    b_coords = np.zeros(500) * u.deg

    # Define the plane in the galactic frame and transform to equatorial (ICRS)
    galactic_plane = SkyCoord(l=l_coords, b=b_coords, frame="galactic")
    equatorial = galactic_plane.transform_to("icrs")

    # Plot the transformed line
    ax.plot(
        -equatorial.ra.deg,
        equatorial.dec.deg,
        color=galactic_color,
        linewidth=0.5,
        alpha=0.9,
        zorder=5,
        label="Galactic Eq.",
        transform=PLATE_CARREE,
    )

    galactic_poles = [
        (12.8573, 27.1283, "NGP", -2, "top"),
        (0.8572, -27.1283, "SGP", 2, "bottom"),
    ]

    for x, y, label, dy, va in galactic_poles:

        x *= -15

        ax.plot(
            x,
            y,
            marker="+",
            mfc="None",
            ms=7,
            mec=galactic_color,
            mew=0.5,
            alpha=0.9,
            zorder=5,
            transform=PLATE_CARREE,
        )

        ax.text(
            x,
            y + dy,
            label,
            fontsize=8,
            color=galactic_color,
            ha="center",
            va=va,
            alpha=0.9,
            zorder=5,
            bbox=label_box,
            transform=PLATE_CARREE,
        )


def plot_midnight_indicator(ax, sun_d, sky_color):

    x = -sun_d.ra_antisolar
    midnight_color = "#0066cc"

    ax.arrow(
        x,
        73.6,
        dx=0,
        dy=-0.8,
        width=2.0,
        head_width=3.4,
        head_length=0.6,
        fc=sky_color,
        ec=midnight_color,
        lw=0.8,
        alpha=1.0,
        zorder=40,
        transform=PLATE_CARREE,
    )

    ax.text(
        x,
        74.6,
        "Midnight",
        fontsize=8,
        color=midnight_color,
        ha="center",
        va="top",
        alpha=1.0,
        bbox=dict(facecolor=sky_color, edgecolor="None", alpha=1.0, pad=0),
        zorder=40,
        transform=PLATE_CARREE,
    )


def plot_dsos(ax, filename, sky_color, transform):

    ds_color = "#4682b4"

    dso_styles = {
        "EN": ("\u25a1", 8, 0, 0.9),  # □ - emission nebula
        "SNR": ("\u25a1", 8, 0, 0.9),  # □ - supernova remnant
        "GC": ("\u2a01", 8, 0, 0.7),  # ⨁ - globular cluster
        "OC": ("\u25cc", 10, 0, 1.0),  # ◌ - open cluster
    }

    galaxy_marker = mpath.Path.unit_circle().transformed(
        Affine2D().scale(1.0, 0.51)
    )

    try:
        with open(filename, "r", encoding="utf-8") as file:
            for line_num, raw_line in enumerate(file, start=1):
                line = raw_line.strip()

                if not line or line.startswith("#"):
                    continue

                columns = re.split(r"\s{2,}|\t", line)

                if len(columns) < 8:
                    raise DataError(
                        f"'{filename}':{line_num}: "
                        f"expected at least 8 columns, got {len(columns)}"
                    )

                try:
                    name = columns[1]
                    ra = float(columns[2])
                    dec = float(columns[3])
                    dso_tp = columns[5]
                    x_offset = float(columns[6])
                    y_offset = float(columns[7])
                except ValueError as exc:
                    raise DataError(
                        f"'{filename}':{line_num}: " "Invalid DSO data"
                    ) from exc

                valid_types = {"EN", "SNR", "GC", "OC", "GLX", "PN"}

                if dso_tp not in valid_types:
                    raise DataError(
                        f"'{filename}':{line_num}: "
                        f"Unknown DSO type '{dso_tp}'"
                    )

                if not (0 <= ra < 24 and -90 <= dec <= 90):
                    raise DataError(
                        f"'{filename}':{line_num}: " "Coordinates out of range"
                    )

                if not (math.isfinite(x_offset) and math.isfinite(y_offset)):
                    raise DataError(
                        f"'{filename}':{line_num}: " "Invalid label offsets"
                    )

                x = -ra * 15

                if dso_tp == "GLX":
                    ax.plot(
                        x,
                        dec,
                        marker=galaxy_marker,
                        mfc=sky_color,
                        mec=ds_color,
                        ms=8,
                        mew=0.5,
                        alpha=1.0,
                        zorder=9,
                        transform=transform,
                    )

                elif dso_tp == "PN":

                    def make_planetary_nebula_marker(
                        inner_r=0.55, outer_r=1.0
                    ):
                        """Circle of radius inner_r with 4 ticks extending to outer_r."""
                        circle = mpath.Path.unit_circle()
                        verts = [circle.vertices * inner_r]
                        codes = [circle.codes]

                        ticks = np.array(
                            [
                                [0.0, inner_r],
                                [0.0, outer_r],
                                [0.0, -inner_r],
                                [0.0, -outer_r],
                                [-inner_r, 0.0],
                                [-outer_r, 0.0],
                                [inner_r, 0.0],
                                [outer_r, 0.0],
                            ]
                        )
                        tick_codes = [mpath.Path.MOVETO, mpath.Path.LINETO] * 4

                        verts.append(ticks)
                        codes.append(tick_codes)
                        return mpath.Path(
                            np.vstack(verts), np.concatenate(codes)
                        )

                    pn_marker = make_planetary_nebula_marker()

                    lines = ax.plot(
                        x,
                        dec,
                        marker=pn_marker,
                        mfc=sky_color,
                        ms=11,
                        mec=ds_color,
                        mew=0.5,
                        linestyle="None",
                        alpha=0.9,
                        zorder=9,
                        clip_on=True,
                        transform=transform,
                    )

                else:
                    # Default to "o" if the type isn't in the dictionary
                    symbol, fontsize, rotation, alpha = dso_styles.get(
                        dso_tp, ("o", 8, 0, 1.0)
                    )

                    ax.text(
                        x,
                        dec,
                        symbol,
                        fontsize=fontsize,
                        color=ds_color,
                        ha="center",
                        va="center",
                        rotation=rotation,
                        alpha=alpha,
                        bbox=dict(
                            facecolor=sky_color,
                            edgecolor="none",
                            pad=0,
                        ),
                        zorder=9,
                        transform=transform,
                    )

                ax.text(
                    x + x_offset,
                    dec + y_offset,
                    name,
                    fontsize=8,
                    fontstyle="italic",
                    color=ds_color,
                    ha="left",
                    va="center",
                    alpha=0.5,
                    bbox=dict(
                        facecolor=sky_color,
                        edgecolor="none",
                        alpha=1.0,
                        pad=0,
                    ),
                    zorder=9,
                    transform=transform,
                )

    except FileNotFoundError:
        raise DataError(f"'{filename}' not found. ")


def plot_stars(ax, df, earth, t, J2000):

    # Remove entries without coordinates.
    df = df[df["ra_hours"].notnull() & df["dec_degrees"].notnull()]

    # Select bright stars.
    df = df[df["magnitude"] <= 6.5]

    # Create one Skyfield Star containing the whole catalog.
    bright_stars = Star.from_dataframe(df)

    astrometric = earth.at(t).observe(bright_stars)
    ra, dec, _ = astrometric.radec(J2000)

    spectral_colors = {
        "O": "#9bb0ff",
        "B": "#aabfff",
        "A": "#cad7ff",
        "F": "#f8f7ff",
        "G": "#fff4ea",
        "K": "#ffd2a1",
        "M": "#ffcc6f",
    }

    star_colors = [
        spectral_colors.get(str(s).strip()[:1], "#ffffff")
        for s in df["spectral_type"]
    ]

    marker_size = 20 * 10 ** (df["magnitude"] / -3.0)

    ax.scatter(
        -ra.degrees,
        dec.degrees,
        marker_size,
        color=star_colors,
        linewidth=0.0,
        zorder=10,
        transform=PLATE_CARREE,
    )


def add_bright_star_labels(ax):

    # Bright star labels and anchor points: (name, RA hours, Dec degrees)
    bright_stars = [
        ("α Centauri", 14.66, -60.83),
        ("Achernar", 1.63, -57.23),
        ("Acrux", 12.44, -62.1),
        ("Aldebaran", 5.1, 15.8),
        ("Altair", 19.83, 8.87),
        ("Antares", 16.48, -26.43),
        ("Arcturus", 14.26, 19.18),
        ("Betelgeuse", 5.9, 9.5),
        ("Canopus", 6.4, -52.7),
        ("Capella", 5.28, 46.0),
        ("Castor", 7.6, 34.5),
        ("Deneb", 20.68, 45.28),
        ("Hadar", 14.06, -58.37),
        ("Fomalhaut", 22.96, -29.62),
        ("Mimosa", 12.75, -58.3),
        ("Pollux", 7.8, 27.6),
        ("Procyon", 7.65, 5.22),
        ("Regulus", 10.15, 11.55),
        ("Rigel", 5.24, -8.2),
        ("Sirius", 6.75, -12.41),
        ("Spica", 13.42, -11.17),
        ("Vega", 18.62, 38.78),
    ]

    for name, ra, dec in bright_stars:
        ax.text(
            -(ra * 15) + 1,
            dec - 0.51,
            name,
            fontstyle="italic",
            color="#808080",
            fontsize=8,
            ha="left",
            va="top",
            alpha=0.7,
            zorder=10,
            transform=PLATE_CARREE,
        )


def plot_constellations(ax, constellation_lines):

    # Lines
    line_color = "#ff4000"
    alpha = 0.75
    linewidth = 0.29
    zorder = 7

    drawn_segments = set()

    for constellation, ra, dec in constellation_lines:
        for i in range(len(ra) - 1):

            ra1 = ra[i]
            ra2 = ra[i + 1]
            dec1 = dec[i]
            dec2 = dec[i + 1]

            # Treat A-B and B-A as the same segment.
            p1 = (ra1, dec1)
            p2 = (ra2, dec2)
            segment = tuple(sorted((p1, p2)))

            if segment in drawn_segments:
                continue

            drawn_segments.add(segment)

            # Does this segment cross 0h / 24h?
            if abs(ra2 - ra1) > 12.0:

                if ra1 < ra2:
                    ra1, ra2 = ra2, ra1
                    dec1, dec2 = dec2, dec1

                ra2_unwrapped = ra2 + 24.0

                fraction = (24.0 - ra1) / (ra2_unwrapped - ra1)
                dec_edge = dec1 + fraction * (dec2 - dec1)

                ax.plot(
                    [-ra1 * 15, -360],
                    [dec1, dec_edge],
                    color=line_color,
                    linewidth=linewidth,
                    alpha=alpha,
                    zorder=zorder,
                    transform=PLATE_CARREE,
                )

                ax.plot(
                    [0, -ra2 * 15],
                    [dec_edge, dec2],
                    color=line_color,
                    linewidth=linewidth,
                    alpha=alpha,
                    zorder=zorder,
                    transform=PLATE_CARREE,
                )

                continue

            ax.plot(
                [-ra1 * 15, -ra2 * 15],
                [dec1, dec2],
                color=line_color,
                linewidth=linewidth,
                alpha=alpha,
                zorder=zorder,
                transform=PLATE_CARREE,
            )

    # Boundaries
    filename = BOUNDARIES_FILE
    bound_color = "#d3d3d3"
    linewidth = 0.5
    linestyle = "dotted"
    alpha = 0.6
    zorder = 8

    all_segments = []
    segment = []
    previous_ra = None
    previous_dec = None

    try:
        with open(filename, "r", encoding="utf-8") as f:
            for line_num, raw_line in enumerate(f, start=1):
                line = raw_line.strip()

                if not line or line.startswith("#"):
                    if segment:
                        all_segments.append(segment)
                        segment = []
                    previous_ra = None
                    previous_dec = None
                    continue

                try:
                    columns = line.split()
                    if len(columns) < 2:
                        raise DataError(
                            f"'{filename}':{line_num}: "
                            f"expected at least 2 values, got {len(columns)}"
                        )
                    ra, dec = map(float, columns[:2])
                    if not (0 <= ra <= 24 and -90 <= dec <= 90):
                        raise DataError(
                            f"'{filename}':{line_num}: "
                            "Coordinates out of range"
                        )

                except ValueError as err:
                    raise DataError(f"'{filename}' on line {line_num}: {err}")

                # Crossing the 24h -> 0h boundary
                if previous_ra is not None and abs(ra - previous_ra) > 12:
                    if previous_ra > ra:
                        # Example: 23.8h -> 0.2h
                        ra2 = ra + 24.0
                        denom = ra2 - previous_ra
                        if denom == 0:
                            raise DataError(
                                f"Math error in '{filename}' on line "
                                f"{line_num}: duplicate RA seam crossing."
                            )

                        fraction = (24.0 - previous_ra) / denom
                        seam_dec = previous_dec + fraction * (
                            dec - previous_dec
                        )

                        # Finish current segment at 24h
                        segment.append((-360.0, seam_dec))
                        all_segments.append(segment)

                        # Start new segment at 0h
                        segment = [(0.0, seam_dec)]

                    else:
                        # Example: 0.2h -> 23.8h
                        ra2 = ra - 24.0
                        denom = ra2 - previous_ra
                        if denom == 0:
                            raise DataError(
                                f"Math error in '{filename}' on line "
                                f"{line_num}: duplicate RA seam crossing."
                            )

                        fraction = (0.0 - previous_ra) / denom
                        seam_dec = previous_dec + fraction * (
                            dec - previous_dec
                        )

                        # Finish current segment at 0h
                        segment.append((0.0, seam_dec))
                        all_segments.append(segment)

                        # Start new segment at 24h
                        segment = [(-360.0, seam_dec)]

                segment.append((-15 * ra, dec))
                previous_ra = ra
                previous_dec = dec

        if segment:
            all_segments.append(segment)

    except FileNotFoundError:
        raise DataError(f"'{filename}' not found.")

    except PermissionError:
        raise DataError(f"Permission denied reading '{filename}'.")
    except UnicodeDecodeError:
        raise DataError(f"'{filename}' is not valid UTF-8 text.")
    except OSError as err:
        raise DataError(f"System error reading '{filename}': {err}")

    if not all_segments:
        raise DataError(f"No valid boundary data found in '{filename}'.")

    # Plot all parsed segments cleanly
    for seg in all_segments:
        x, y = zip(*seg)
        ax.plot(
            x,
            y,
            color=bound_color,
            linewidth=linewidth,
            linestyle=linestyle,
            alpha=alpha,
            zorder=zorder,
            transform=PLATE_CARREE,
        )

    # Labels
    filename = LABELS_FILE
    coordinates = []

    # 1. File reading & data parsing block
    try:
        with open(filename, "r", encoding="utf-8") as file:
            for line_num, line in enumerate(file, start=1):
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue

                columns = re.split(r"\s{2,}|\t", stripped)
                if len(columns) < 2:
                    raise DataError(
                        f"'{filename}':{line_num}: "
                        f"expected at least 2 values, got {len(columns)}"
                    )

                try:
                    x = float(columns[0])
                    y = float(columns[1])
                except ValueError as err:
                    raise DataError(
                        f"Data error in '{filename}' on line {line_num}: {err}"
                    )

                if not (0 <= x <= 24 and -90 <= y <= 90):
                    raise DataError(
                        f"'{filename}':{line_num}: " "Coordinates out of range"
                    )

                coordinates.append((x, y))

    except FileNotFoundError:
        raise DataError(f"'{filename}' not found.")
    except PermissionError:
        raise DataError(f"Permission denied reading '{filename}'.")
    except UnicodeDecodeError:
        raise DataError(f"'{filename}' is not valid UTF-8 text.")
    except OSError as err:
        raise DataError(f"System error reading '{filename}': {err}")

    if not coordinates:
        raise DataError(f"No valid coordinate data found in '{filename}'.")

    # 2. Plotting block (runs only if the file loaded cleanly)
    for x, y in coordinates:
        pos = position_of_radec(x, y)

        abbreviation = CONSTELLATION_AT(pos)

        ax.text(
            -(x * 15),
            y,
            abbreviation,
            ha="center",
            va="center",
            fontsize=9,
            color="#808080",
            alpha=0.5,
            zorder=3,
            transform=PLATE_CARREE,
        )


def plot_sun(ax, sun_d):

    star = mpath.Path.unit_regular_star(22)

    ax.scatter(
        -sun_d.ra.degrees,
        sun_d.dec.degrees,
        s=380,
        marker=star,
        facecolor="#ffd700",
        edgecolor="#ff0000",
        linewidth=0.25,
        zorder=20,
        transform=PLATE_CARREE,
    )


def plot_moon(ax, moon_d):

    # Correct for the reference orientation of waxing/waning Moon images
    moon_image_zero_angle = 270.0 if moon_d.phase <= 180.0 else 90.0
    moon_rot_angle = (moon_d.rotation_angle - moon_image_zero_angle) % 360.0

    moon_file = ASSETS_DIR / "moon_phases" / f"{moon_d.phase_index}.png"
    try:
        with Image.open(moon_file) as image:
            # Force Pillow to decode the entire image to catch truncated/corrupted data
            image.load()

            rotated_image = image.rotate(
                moon_rot_angle,
                expand=True,
                resample=Image.Resampling.BICUBIC,
            )

        imagebox = OffsetImage(rotated_image, zoom=0.7)
        ab = AnnotationBbox(
            imagebox,
            (-moon_d.ra.degrees, moon_d.dec.degrees),
            xycoords=PLATE_CARREE._as_mpl_transform(ax),
            zorder=30,
            frameon=False,
            box_alignment=(0.5, 0.5),
        )
        ax.add_artist(ab)

    except FileNotFoundError:
        raise DataError(f"'{moon_file}' not found.")
    except OSError as exc:
        raise DataError(f"Could not read '{moon_file}'") from exc


def draw_grid(ax, sky_color):
    grid_color = "#808080"

    decs = [-60, -40, -20, 20, 40, 60]
    ras = [4, 8, 12, 16, 20]

    label_bbox = dict(facecolor=sky_color, edgecolor="none", alpha=0.5, pad=3)

    label_kwargs = dict(
        fontsize=8,
        color=grid_color,
        alpha=1.0,
        zorder=3,
        bbox=label_bbox,
        transform=PLATE_CARREE,
    )

    gl = ax.gridlines(
        crs=PLATE_CARREE,
        linewidth=0.5,
        color=grid_color,
        alpha=0.5,
        linestyle="-",
        zorder=3,
        draw_labels=False,
    )

    gl.xlocator = mticker.FixedLocator([60, 120, 180, -120, -60])
    gl.ylocator = mticker.FixedLocator(decs)

    for dec in decs:
        ax.text(
            359,
            dec,
            f"{dec}°",
            ha="right",
            va="center",
            **label_kwargs,
        )

        ax.text(
            1,
            dec,
            f"{dec}°",
            ha="left",
            va="center",
            **label_kwargs,
        )

    for ra in ras:
        x = -ra * 15

        ax.text(x, 74.6, f"{ra}h", ha="center", va="top", **label_kwargs)

        ax.text(
            x,
            -74.6,
            f"{ra}h",
            ha="center",
            va="bottom",
            **label_kwargs,
        )


# ============================================================
# Planet processing
# ============================================================


class PlanetProcessor:

    def __init__(self, eph, ax, earth, sun, t, sky_color, J2000):
        self.eph = eph
        self.earth = earth
        self.t = t
        self.J2000 = J2000
        self.ax = ax
        self.sky_color = sky_color
        self.plate_carree = PLATE_CARREE
        self.sun = sun

        self.earth_at_t = self.earth.at(self.t)
        self.apparent_sun = self.earth_at_t.observe(self.sun).apparent()

    def calculate(
        self,
        planet_name,
        planet_color,
        planet_symbol,
        planet_order,
        planet_diameter,
    ) -> PlanetData:

        planet = self.eph[planet_name + " barycenter"]

        # Position
        astrometric = self.earth_at_t.observe(planet)
        ra, dec, distance = astrometric.radec(self.J2000)
        ra_formatted, dec_formatted = format_radec(ra, dec)

        # Elongation
        apparent_planet = astrometric.apparent()
        elongation, direction = get_elongation_and_direction(
            self.apparent_sun, apparent_planet
        )
        elongation_formatted = f"{elongation:.1f}°"

        # Magnitude
        magnitude = planetary_magnitude(astrometric)
        magnitude_formatted = f"{magnitude:+.1f}"

        phase_angle = apparent_planet.phase_angle(self.sun)
        val_degrees = phase_angle.degrees
        phase_angle_formatted = f"{val_degrees:.1f}°"

        # Distance
        distance_au = distance.au
        distance_formatted = f"{distance_au:.3f}"

        # Diameter
        apparent_diameter = Angle(
            radians=2 * np.arcsin(planet_diameter / (2 * distance.km))
        )

        diameter_formatted = f'{apparent_diameter.arcseconds():.1f}"'

        # Illumination
        fraction = apparent_planet.fraction_illuminated(self.sun)
        illumination_formatted = f"{fraction * 100:.1f}%"

        # Constellation
        constellation = get_constellation(ra, dec)

        # Z-order (adjust for inner planets)
        text_order = planet_order
        box_alpha = 0.6

        if distance_au < 1.0 and elongation < 8.0:
            if planet_name == "Mercury":
                planet_order = 22
                text_order = 22
                box_alpha = 0.0
            elif planet_name == "Venus":
                planet_order = 21
                text_order = 21
                box_alpha = 0.0

        return PlanetData(
            name=planet_name,
            symbol=planet_symbol,
            color=planet_color,
            ra=ra,
            dec=dec,
            ra_formatted=ra_formatted,
            dec_formatted=dec_formatted,
            elongation_formatted=elongation_formatted,
            direction=direction,
            magnitude=magnitude,
            magnitude_formatted=magnitude_formatted,
            distance_formatted=distance_formatted,
            diameter_formatted=diameter_formatted,
            phase_angle_formatted=phase_angle_formatted,
            illumination_formatted=illumination_formatted,
            constellation=constellation,
            planet_order=planet_order,
            text_order=text_order,
            box_alpha=box_alpha,
        )

    def print_planet(self, p: PlanetData):

        print(p.name.upper())
        print(f"RA (J2000): {p.ra_formatted}")
        print(f"Dec (J2000): {p.dec_formatted}")
        print(f"Elongation: {p.elongation_formatted} {p.direction}")
        print(f"Magnitude: {p.magnitude_formatted}")
        print(f"Phase angle: {p.phase_angle_formatted}")
        print(f"Illumination: {p.illumination_formatted}")
        print(f"Distance: {p.distance_formatted} au")
        print(f"Apparent diameter: {p.diameter_formatted}")
        print(f"Constellation: {p.constellation}")
        print()

    def plot_planet(self, p: PlanetData):

        # Limit marker sizes for readability:
        # keep faint outer planets visible and bright planets from
        # dominating.
        size = 20 * 10 ** (p.magnitude / -3.0)
        size = np.clip(size, 1, 50)

        if p.name in ("Uranus", "Neptune"):
            p_yoffset = 0.5
        elif p.name in ("Venus", "Jupiter"):
            p_yoffset = 1.5
        else:
            p_yoffset = 1.3

        fontsize = 12

        planet_label = f"{p.symbol} - {p.name}"
        planet_ra = -p.ra.degrees

        self.ax.scatter(
            planet_ra,
            p.dec.degrees,
            s=size,
            marker="o",
            color=p.color,
            label=planet_label,
            alpha=1.0,
            zorder=p.planet_order,
            transform=self.plate_carree,
        )

        self.ax.text(
            planet_ra,
            p.dec.degrees + p_yoffset,
            p.symbol,
            fontsize=fontsize,
            color="#808080",
            ha="center",
            va="bottom",
            transform=self.plate_carree,
            bbox=dict(
                facecolor=self.sky_color,
                edgecolor="none",
                alpha=p.box_alpha,
                pad=0,
            ),
            zorder=p.text_order,
        )


def customize_toolbar(fig):
    toolbar = fig.canvas.manager.toolbar

    if toolbar is None:
        return

    # Keep only Save
    for name, button in list(toolbar._buttons.items()):
        if name != "Save":
            button.pack_forget()

    # Add separator
    separator = tk.Frame(
        toolbar, width=1, height=18, relief=tk.SUNKEN, borderwidth=1
    )
    separator.pack(side=tk.LEFT, padx=4)

    # Add Exit
    exit_button = tk.Button(
        toolbar,
        text=" ⏻ ",
        command=fig.canvas.manager.window.destroy,
        font=("Arial", 14, "bold"),
        fg="green",
        relief="flat",
    )
    exit_button.pack(side=tk.LEFT, padx=2)

    # Exit button hover behavior
    def on_enter(event):
        exit_button["foreground"] = "red"
        toolbar.set_message("Exit the program")

    def on_leave(event):
        exit_button["foreground"] = "green"
        toolbar.set_message("")

    exit_button.bind("<Enter>", on_enter)
    exit_button.bind("<Leave>", on_leave)


# ============================================================
# Main
# ============================================================


def main():

    try:
        eph = load("de421.bsp")
    except (OSError, ValueError) as exc:
        raise DataError(f"Could not load the DE421 ephemeris: {exc}") from exc

    earth = eph["earth"]
    sun = eph["sun"]
    moon = eph["moon"]

    ts = load.timescale()
    t = ts.now()

    # Set time manually if desired
    # t = ts.utc(2026,12, 16, 0, 40, 0)

    J2000 = ts.tt(2000, 1, 1, 12, 0, 0)

    sun_d = get_sun_data(earth, sun, t, J2000)
    moon_d = get_moon_data(eph, earth, sun, moon, t, J2000)

    df = load_bsc5(YBSC_FILE)
    constellation_lines = load_constellation_lines(LINES_FILE, df)

    # Get screen size
    root = tk.Tk()
    sw = root.winfo_screenwidth()
    sh = root.winfo_screenheight()
    root.destroy()

    # Set window size
    fh = sh / 120
    fw = fh * 1.545

    # Window size in pixels
    fw1 = int(fw * 100)
    fh1 = int(fh * 100)
    fig = plt.figure(figsize=(fw, fh), dpi=100)

    # Disable zoom
    manager = plt.get_current_fig_manager()
    manager.window.resizable(False, False)

    # Remove white margins
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    # Window position
    hc = int((sw - fw1) / 2)
    vc = int((sh - fh1) / 7)
    hwc = f"{hc:+d}{vc:+d}"

    try:
        manager.window.wm_geometry(hwc)
    except AttributeError:
        pass

    plt.get_current_fig_manager().set_window_title(
        "Python Celestial Map - Mercator Projection"
    )

    # Projection
    projection = ccrs.Mercator(
        central_longitude=180.0, min_latitude=-80.0, max_latitude=80.0
    )
    ax = plt.axes(projection=projection)
    ax.set_global()
    ax.set_extent([360, 0, -75, 75], crs=PLATE_CARREE)

    # Background
    sky_color = "#001f33"
    ax.patch.set_facecolor(sky_color)
    plt.rcParams["axes.facecolor"] = "black"

    # Milky Way
    plot_milky_way(ax)

    # Reference lines
    plot_reference_lines(ax, t, ts, earth, sun)

    # Midnight
    plot_midnight_indicator(ax, sun_d, sky_color)

    # Deep Sky
    plot_dsos(
        ax=ax,
        filename=DSO_FILE,
        sky_color=sky_color,
        transform=PLATE_CARREE,
    )

    # Stars
    plot_stars(ax, df, earth, t, J2000)
    add_bright_star_labels(ax)

    # Constellations
    plot_constellations(ax, constellation_lines)

    # Sun
    plot_sun(ax, sun_d)

    # Moon
    plot_moon(ax, moon_d)

    print()

    print("SUN")
    print(f"RA (J2000): {sun_d.ra_formatted}")
    print(f"Dec (J2000): {sun_d.dec_formatted}")
    print(f"Magnitude: {sun_d.magnitude_formatted}")
    print(f"Distance: {sun_d.distance_formatted} au")
    print(f"Apparent diameter: {sun_d.diameter_formatted}")
    print(f"Constellation: {sun_d.constellation}")

    print()

    print("MOON")
    print(f"RA (J2000): {moon_d.ra_formatted}")
    print(f"Dec (J2000): {moon_d.dec_formatted}")
    print(f"Elongation: {moon_d.elongation_formatted}")
    print(f"Magnitude: {moon_d.magnitude_formatted}")
    print(f"Phase angle: {moon_d.phase_angle_formatted}")
    print(f"Illumination: {moon_d.illumination_formatted}")
    print(f"Distance: {moon_d.distance_formatted} km")
    print(f"Apparent diameter: {moon_d.diameter_formatted}")
    print(f"Age: {moon_d.age_formatted} days ({moon_d.phase_name})")
    print(f"Constellation: {moon_d.constellation}")
    print()

    # Planets
    processor = PlanetProcessor(
        eph=eph,
        t=t,
        sun=sun,
        earth=earth,
        ax=ax,
        sky_color=sky_color,
        J2000=J2000,
    )

    for name, color, symbol, order, diameter in PLANETS:
        planet = processor.calculate(name, color, symbol, order, diameter)

        processor.print_planet(planet)
        processor.plot_planet(planet)

    # Equatorial grid
    draw_grid(ax, sky_color)
    customize_toolbar(fig)

    # Legend
    leg = ax.legend(
        title=t.utc_strftime(),
        loc="lower right",
        alignment="left",
        facecolor=sky_color,
        ncols=2,
        fontsize=8,
        labelcolor="#808080",
        framealpha=0.7,
        edgecolor="none",
    )

    leg.set_zorder(100)

    leg.get_title().set_fontsize(12)
    leg.get_title().set_color("#ffffff")
    leg.get_title().set_family("serif")

    print(f"Time: {t.utc_strftime()}")

    plt.show()


if __name__ == "__main__":
    try:
        main()
    except EphemerisRangeError as exc:
        print(
            f"Error: Date outside the ephemeris range: {exc}",
            file=sys.stderr,
        )
        sys.exit(1)
    except (DataError, OSError, UnicodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

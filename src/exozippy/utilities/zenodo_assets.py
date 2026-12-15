"""Every Zenodo record EXOZIPPy downloads from, pinned in one place.

This is the ONE table of what the code fetches from Zenodo: for each record,
its id, its concept record (the DOI that names "this dataset, any version"),
what to cite, and for each file its name, size and md5. The download
machinery is :mod:`exozippy.utilities.zenodo`; the loaders that need a file
(``components/sed/plot_spectra.py``, ``models/MIST/eep_grid.py``, ...) ask this
module for its pin and hand the result to ``zenodo.fetch_assets``. Nothing
else in the tree may carry a Zenodo size, md5 or record id (review 4.9.2,
JDE ruling 2026-10-01).

The records stay SEPARATE, one per dataset, so each is versioned and cited
on its own; they are grouped for humans by the Zenodo community
https://zenodo.org/communities/exozippy.

Publishing a new version of a record
------------------------------------
1. On Zenodo, open the record and choose "New version"; upload the files
   and publish. Zenodo assigns a new record id under the same concept id.
2. Update that record's ONE entry below: ``record_id``, and every changed
   file's ``size`` and ``md5`` (from ``https://zenodo.org/api/records/<id>``,
   where ``files[*].checksum`` reads ``md5:<hex>``). The concept id does not
   change. ``scripts/zenodo_publish.py pin --record <id> --update-registry``
   does this step (and the upload before it; see ``docs/zenodo.md``).
3. Run the network test, which re-reads every record's API and compares it
   with this table::

       pytest tests/test_zenodo_assets.py -n0

Every cache (the destination directory and the machine cache behind
``fetch_assets``, which CI keeps between runs keyed on this file's hash) is
keyed by size and md5, so the old version's copies are simply never matched
again.

Adding a new record
-------------------
Add its entry to RECORDS and name its loader module in OWNERS; that module
must expose ``fetch_all()``. Nothing else is needed for the test suite's
prewarm and CI's download cache to cover it.

There is deliberately no logic here beyond lookup, and no fallback: an
unknown record or file is a bookkeeping error in the caller and raises
KeyError naming it.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Mapping

# The community every record below is published into.
COMMUNITY_URL = "https://zenodo.org/communities/exozippy"

_DOI_PREFIX = "10.5281/zenodo."


@dataclass(frozen=True)
class ZenodoFile:
    """One pinned file: its byte count and md5, as the record's API reports."""

    size: int
    md5: str


@dataclass(frozen=True)
class ZenodoRecord:
    """One published Zenodo record version and the files EXOZIPPy reads.

    ``record_id`` is the published VERSION the pins describe;
    ``concept_record_id`` groups every version of the dataset. ``files``
    lists every file in the record, and the network test asserts it is the
    whole record, not a subset. ``citation_key`` is the record's entry in
    ``latex/references.bib`` -- None for a record no generated paper cites
    yet (cite it by ``doi``); a test checks every key named here exists.
    """

    record_id: int
    concept_record_id: int
    title: str
    creators: tuple[str, ...]
    files: Mapping[str, ZenodoFile]
    citation_key: str | None
    # {filename: md5s of that file in EARLIER published versions}.  An owner
    # that finds a file on disk matching one of these has a checkout that
    # predates the pin, not a local edit: it re-fetches the pinned version
    # (bc_tables._check_present) instead of raising "regenerated locally".
    # Filled when a record is re-versioned; empty for a first version.
    superseded: Mapping[str, tuple[str, ...]] = MappingProxyType({})

    @property
    def doi(self) -> str:
        """DOI of this version (what a paper using these exact files cites)."""
        return f"{_DOI_PREFIX}{self.record_id}"

    @property
    def concept_doi(self) -> str:
        """DOI of the dataset, resolving to its latest version."""
        return f"{_DOI_PREFIX}{self.concept_record_id}"

    @property
    def record_url(self) -> str:
        return f"https://zenodo.org/records/{self.record_id}"

    @property
    def api_url(self) -> str:
        return f"https://zenodo.org/api/records/{self.record_id}"

    def file_url(self, filename: str) -> str:
        """Download URL of one file of this record."""
        self.file(filename)
        return f"{self.record_url}/files/{filename}"

    def file(self, filename: str) -> ZenodoFile:
        """The pin of one file; raises KeyError naming it if unknown."""
        if filename not in self.files:
            raise KeyError(
                f"'{filename}' is not a file of Zenodo record "
                f"{self.record_id} ({self.title}); its files are "
                f"{sorted(self.files)}."
            )
        return self.files[filename]


def _pins(table: Mapping[str, tuple[int, str]]) -> Mapping[str, ZenodoFile]:
    """Freeze a {filename: (size, md5)} table."""
    return MappingProxyType(
        {name: ZenodoFile(size=s, md5=m) for name, (s, m) in table.items()}
    )


RECORDS: Mapping[str, ZenodoRecord] = MappingProxyType(
    {
        # NextGen model spectra, resampled to R=150. Consumer: the SED
        # figure only (fetched by components/sed/plot_spectra.py, read by
        # components/sed/plot.py); no BC is computed from them.
        "nextgen_spectra": ZenodoRecord(
            record_id=20547997,
            concept_record_id=20547996,
            title=(
                "NextGen Model spectra resampled to R=150 for EXOZIPPy SED "
                "plotting"
            ),
            creators=("Sandhaus, Phoebe", "Eastman, Jason"),
            citation_key=None,
            files=_pins(
                {
                    "NextGen.spectra.csv": (
                        259149813,
                        "7a2b81333f6a5bfccd4cbc07bdea6648",
                    ),
                    "NextGen.wavelength.csv": (
                        60943,
                        "29ae520da3a5b7b3c407688abba7abf2",
                    ),
                }
            ),
        ),
        # The per-facility NextGen bolometric-correction tables. Consumer:
        # models/NextGen/bc_tables.py (fetched per facility on first use,
        # via components/sed/bc_grid.py).
        "nextgen_bc_tables": ZenodoRecord(
            record_id=25220245,
            concept_record_id=23074950,
            title="Bolometric Correction Grids for EXOZIPPy",
            creators=("Eastman, Jason", "Sandhaus, Phoebe"),
            citation_key="Eastman:2026bc",
            files=_pins(
                {
                    "2MASS.bc.parquet": (
                        4657662,
                        "e107d9083fa1e835fbd8d13db51fc930",
                    ),
                    "DECam.bc.parquet": (
                        7637171,
                        "edb88bcea550ba869f97cf015c6e4aad",
                    ),
                    "Euclid.bc.parquet": (
                        6146526,
                        "5edc51191582bd958b9d5ac03293b1e9",
                    ),
                    "GAIA.bc.parquet": (
                        9190688,
                        "a2549c1a2b4e06e749be20c8fda72ebb",
                    ),
                    "GALEX.bc.parquet": (
                        3172554,
                        "989cd4b509c765f0eeeb7bc51b61530a",
                    ),
                    "Gemini.bc.parquet": (
                        3183670,
                        "fc282c27d8e16f0327c46dbaa71d3024",
                    ),
                    "Generic.bc.parquet": (
                        27097640,
                        "bae2d90221e86d72fe7d18682e24e83d",
                    ),
                    "HST.bc.parquet": (
                        16721880,
                        "853e94691ae34dfa2e28f2f3f2de8c87",
                    ),
                    "Keck.bc.parquet": (
                        7651977,
                        "60a809d4f9cd87ae3df4f3e2d5370f5a",
                    ),
                    "Kepler.bc.parquet": (
                        1678086,
                        "a6c76b802266415a7b14c198c924ac06",
                    ),
                    "MANIFEST.txt": (
                        1285,
                        "90e6948028e5f3f405629b7289748138",
                    ),
                    "MOA.bc.parquet": (
                        1676215,
                        "5943fc83a7ca05b4a5ea8c696af9c90f",
                    ),
                    "NextGen.fbol.parquet": (
                        155502,
                        "cb7e31ce485339d7a4fd2cd904f7c69e",
                    ),
                    "NextGen.magsys.csv": (
                        6288,
                        "329bf1f6472232aac6a99cd1030d206f",
                    ),
                    "PAN-STARRS.bc.parquet": (
                        6124442,
                        "302bcb4f70f535565f4dc1d5e973760e",
                    ),
                    "Roman.bc.parquet": (
                        12124062,
                        "2835365b7e05d637a057d8ed1fa0a96f",
                    ),
                    "SLOAN.bc.parquet": (
                        7627940,
                        "544ff3787bf8c53a22b62f19eeffa1c0",
                    ),
                    "Spitzer.bc.parquet": (
                        1676249,
                        "53099f20ea893d085662e601e462a582",
                    ),
                    "TESS.bc.parquet": (
                        1668835,
                        "9dfb9fc635b3fe00fa4527e0e7e0b01e",
                    ),
                    "TYCHO.bc.parquet": (
                        9157485,
                        "ed3ea5e7af491a713f4984f5d82c26b1",
                    ),
                    "UKIRT.bc.parquet": (
                        1676233,
                        "4cca5443ceaa221234efe2236806f156",
                    ),
                    "VISTA.bc.parquet": (
                        7639094,
                        "8314f4812828a7fe7250787708b880c2",
                    ),
                    "WISE.bc.parquet": (
                        6146459,
                        "be75bf46c29d0a0d39b113fbf79cc28b",
                    ),
                }
            ),
            superseded=MappingProxyType(
                {
                    "2MASS.bc.parquet": (
                        "e1652abdc37fdaa0d5184082c934d556",
                        "df84dc4426a1b29e7eceebb55d798c08",
                        "41ff8f2f6e9a1b88f3f085f128dfcc2a",
                    ),
                    "DECam.bc.parquet": (
                        "d1de7d2982f3d063d30e4c61f9158d4d",
                        "70125ddd529509a919dbd8e581b581fa",
                    ),
                    "Euclid.bc.parquet": (
                        "62024fc0e1c50282d6c7f4316ded6514",
                        "bdb1ae5800983b1e0d5c409fbe626bef",
                        "cc8ab258863d077a7b9aec4b57fbf927",
                        "44925baf29ad0d1d4d3cedd4d45abc07",
                    ),
                    "GAIA.bc.parquet": (
                        "2cc2d287845c545311d3603d9d8e7ca1",
                        "0c9654322c0d31ea8fa79a8dee7a3093",
                        "073dcf7acbd6195478954cc13a9fd742",
                    ),
                    "GALEX.bc.parquet": (
                        "312aa5c70cb4af590f4c3ea72c7c2a2f",
                        "d2e5d6ff3d9684d5a9bcf95ff3e56221",
                        "e5f774a917144a0c942ea65e2a613b11",
                    ),
                    "Gemini.bc.parquet": (
                        "338a0e5c881dbc74c90178f1e6877484",
                        "efae58a2bd2ec304f096279749bdec37",
                        "73e689d4edafe76052f29f16e5ee9d52",
                    ),
                    "Generic.bc.parquet": (
                        "8be88a528f8c44cfef3938fbb3fe8aca",
                        "a652a7f764e5e59666cdc04fc8cfe866",
                        "4e067a46d646edd2991141f5a3cdd728",
                    ),
                    "HST.bc.parquet": (
                        "e15b38a7954be5965bd7aa4308d793d6",
                        "e3d1aa595ddaed04abd3864f5428d5ac",
                    ),
                    "Keck.bc.parquet": (
                        "63cba00fba46704f3bc8f8441793c648",
                        "73ac7988b7b485955190ce43f62151af",
                        "7b0be59aef0304dcc68b03a7831b7b85",
                    ),
                    "Kepler.bc.parquet": (
                        "606e467e3c667fe9dbc0c3bd8fa26e08",
                        "6e506f9f70df6480522cc84842a55773",
                        "9b21575a77dd737b6f0fa4d43c00b52d",
                    ),
                    "MANIFEST.txt": (
                        "8c65d179e6c6c24e33bb0321bf76739c",
                        "10c38a1260e0b7c05169e47d62a57ccd",
                        "17928a49ba335de1754341dae2ab9b74",
                    ),
                    "MOA.bc.parquet": (
                        "3d79808e26f102186d775261ef34a1c8",
                        "6626f019e4bfea76729c99742d2125bd",
                    ),
                    "PAN-STARRS.bc.parquet": (
                        "1c76d5b1521cd837f02d55b9dfc91751",
                        "99051cdc9a0aedbdcdfb73ed97026916",
                        "8f5d5a4c24ad21a93028b52e4414e1ab",
                    ),
                    "Roman.bc.parquet": (
                        "991c29ea7d093b6a00dba3b2b2d01f6d",
                        "e573360c53ad4d8bfd2df39973e208df",
                        "5e431ef09b0a65a4471f6598f7f7cdae",
                    ),
                    "SLOAN.bc.parquet": (
                        "51b6c69b2ff514c9c8a27568197c14d1",
                        "de6cccbd1aa0d3369d917c1169e6212d",
                        "95c997b768f763faf51ed41305ff2dcb",
                    ),
                    "Spitzer.bc.parquet": (
                        "348c1cb2ec201be2f7587c72de974434",
                        "b8be7a6b8eafc0c032c1e3a76a162d52",
                    ),
                    "TESS.bc.parquet": (
                        "3dd067c5d3fda3b763eab4e19e360784",
                        "a5d1b015f0defe7fd36162cd23834c71",
                        "af9cabbe4018da49e57ccf88c48072ca",
                    ),
                    "TYCHO.bc.parquet": (
                        "2de0966f5e079f2da7895f9d53169473",
                        "5fe4ed31af26dc765d84d5dfef8ed4cd",
                        "6cbe366d4c185da85d9ab399d609b517",
                    ),
                    "UKIRT.bc.parquet": (
                        "2c27deca8fd0c6ef467305e98295fdbe",
                        "c030d83c8f74dcba384523551b00ddf4",
                    ),
                    "VISTA.bc.parquet": (
                        "94efb16c0d4f9f3eb33a0caaf4278f67",
                        "db43d98f986e61339d60241a3cb8814c",
                    ),
                    "WISE.bc.parquet": (
                        "a33bed3bf859c6648d5874573ddcc6b9",
                        "8d48b1c02b733f10c0e77d49f246372e",
                        "7738d148d3dd9e0a37c84720d3737614",
                    ),
                }
            ),
        ),
        # The processed MISTv2.5 EEP track grids, keyed by the
        # {afe}_{vvcrit} stem eep_grid.eep_grid_filename builds. Consumer:
        # models/MIST/eep_grid.py. Version 2 (record 23802906) adds the
        # present-day star_mass and the per-track final_star_mass/final_EEP
        # columns; version 1's eleven columns are carried over bit for bit
        # (components/evolutionarymodel/evolutionarymodel.md).
        "mist_eep_grids": ZenodoRecord(
            record_id=23802906,
            concept_record_id=21893307,
            title="MISTv2.5 model grids for EXOZIPPy",
            creators=("Sandhaus, Phoebe", "Eastman, Jason"),
            citation_key=None,
            files=_pins(
                {
                    "MANIFEST.txt": (
                        73,
                        "4481988eebaf5cdceaed5f4dbbfbd801",
                    ),
                    "afe_p0_vvcrit0.0.grid.parquet": (
                        144797120,
                        "050509775cee55c1ee67232575d83433",
                    ),
                }
            ),
        ),
        # The Claret limb-darkening tables (one parquet per band and law,
        # built by models/Claret/generate_claret_tables.py). Consumer:
        # models/Claret/claret_tables.py (fetched per table on first use, via
        # the band's star_constrains_ld tie).
        "claret_ld_tables": ZenodoRecord(
            record_id=23384502,
            concept_record_id=23384501,
            title="Claret Limb-Darkening Tables for EXOZIPPy",
            creators=("Yee, Samuel", "Eastman, Jason"),
            citation_key="Yee:2026claret",
            files=_pins(
                {
                    "MANIFEST.txt": (
                        3676,
                        "4fa87eff980d7e0f2147c18314d59286",
                    ),
                    "README.md": (
                        8779,
                        "b7ce5a9284abee6e42e601b9f56c60a2",
                    ),
                    "claret_ATLAS_L_vt2.B.linear.parquet": (
                        21079,
                        "7e67bd3642d81bf12e441d1522e2c0fc",
                    ),
                    "claret_ATLAS_L_vt2.B.quad.parquet": (
                        38132,
                        "3145a808c435def2261e2078de287404",
                    ),
                    "claret_ATLAS_L_vt2.CoRoT.linear.parquet": (
                        21670,
                        "32b61fb4157b3e3f23d61c4108301f01",
                    ),
                    "claret_ATLAS_L_vt2.CoRoT.quad.parquet": (
                        35943,
                        "004a00dd71de4a3916795e8447b20535",
                    ),
                    "claret_ATLAS_L_vt2.H.linear.parquet": (
                        19677,
                        "7ef59bce9433fe55e32a6acbe6deff08",
                    ),
                    "claret_ATLAS_L_vt2.H.quad.parquet": (
                        30712,
                        "511bc193f7b714577dcf740b93881747",
                    ),
                    "claret_ATLAS_L_vt2.I.linear.parquet": (
                        20800,
                        "0ffcbd7dd6d01a24dae7589932b27e4e",
                    ),
                    "claret_ATLAS_L_vt2.I.quad.parquet": (
                        33312,
                        "7d150fb1f68456acd5b0dc0666bf0ec9",
                    ),
                    "claret_ATLAS_L_vt2.J.linear.parquet": (
                        19777,
                        "6c36fd7349c5890b30b8df99779b922d",
                    ),
                    "claret_ATLAS_L_vt2.J.quad.parquet": (
                        31353,
                        "a057b3d4b5eeb2560b612ad5ea2b3edc",
                    ),
                    "claret_ATLAS_L_vt2.K.linear.parquet": (
                        19164,
                        "dd7750c63497c3afa3270f6153832ac5",
                    ),
                    "claret_ATLAS_L_vt2.K.quad.parquet": (
                        30028,
                        "eab895a702fcbcfc4c9eb134a8f12eab",
                    ),
                    "claret_ATLAS_L_vt2.Kepler.linear.parquet": (
                        20936,
                        "9fa4cfbd3909e9c4b9cbf9af4d32abb3",
                    ),
                    "claret_ATLAS_L_vt2.Kepler.quad.parquet": (
                        35269,
                        "cf6427a769393b6e83d2594d944e3f7c",
                    ),
                    "claret_ATLAS_L_vt2.R.linear.parquet": (
                        20988,
                        "8797c960acdc2571b73a10893ea3f1f8",
                    ),
                    "claret_ATLAS_L_vt2.R.quad.parquet": (
                        34225,
                        "c6ff95843b4898c0261f0e870943ad70",
                    ),
                    "claret_ATLAS_L_vt2.Sloang.linear.parquet": (
                        21109,
                        "883ad6143efa1afb917d44b52cd72e9a",
                    ),
                    "claret_ATLAS_L_vt2.Sloang.quad.parquet": (
                        37219,
                        "abf849749bdd118703584e0f4f835f92",
                    ),
                    "claret_ATLAS_L_vt2.Sloani.linear.parquet": (
                        20860,
                        "22af70136ab90c86e95f9f617b86591b",
                    ),
                    "claret_ATLAS_L_vt2.Sloani.quad.parquet": (
                        34178,
                        "57fdbe93a0979ae4cf3f02d4b781754c",
                    ),
                    "claret_ATLAS_L_vt2.Sloanr.linear.parquet": (
                        21237,
                        "1aa4d2f234a9dedb23377c2f0354022f",
                    ),
                    "claret_ATLAS_L_vt2.Sloanr.quad.parquet": (
                        35290,
                        "e553ebbdc6b2412750775442f02af43b",
                    ),
                    "claret_ATLAS_L_vt2.Sloanu.linear.parquet": (
                        23297,
                        "413be1e75b87a182dab7d3f0877c63f8",
                    ),
                    "claret_ATLAS_L_vt2.Sloanu.quad.parquet": (
                        37401,
                        "b7630f6f6ed1b0f2cc584b1d9a35080f",
                    ),
                    "claret_ATLAS_L_vt2.Sloanz.linear.parquet": (
                        21441,
                        "4083e8e6c32ac056096e21cb7785f941",
                    ),
                    "claret_ATLAS_L_vt2.Sloanz.quad.parquet": (
                        33180,
                        "92db2da28df2a266a133ef1a93875f4c",
                    ),
                    "claret_ATLAS_L_vt2.Spit36.linear.parquet": (
                        18957,
                        "7dd0b8fb3302f1f165d0ae4ce816d909",
                    ),
                    "claret_ATLAS_L_vt2.Spit36.quad.parquet": (
                        28704,
                        "0f7345d232615b8582cf841907d9a144",
                    ),
                    "claret_ATLAS_L_vt2.Spit45.linear.parquet": (
                        18014,
                        "76029a22d90c9103a5f7b250b05b6d91",
                    ),
                    "claret_ATLAS_L_vt2.Spit45.quad.parquet": (
                        27137,
                        "6190645e69249a2c7946103851592dda",
                    ),
                    "claret_ATLAS_L_vt2.Spit58.linear.parquet": (
                        17111,
                        "bf3102bea1a41416f1f4d6ec07025bd0",
                    ),
                    "claret_ATLAS_L_vt2.Spit58.quad.parquet": (
                        26461,
                        "58b7536177ca0600a9f0944bc300ff0c",
                    ),
                    "claret_ATLAS_L_vt2.Spit80.linear.parquet": (
                        16919,
                        "00e7b3747cc8b290a6031eda52fa1aa3",
                    ),
                    "claret_ATLAS_L_vt2.Spit80.quad.parquet": (
                        25149,
                        "df0715fd90b9626afed3f9f570212f3f",
                    ),
                    "claret_ATLAS_L_vt2.Stromb.linear.parquet": (
                        21367,
                        "b7b49cb501fce62fffd824c11d324295",
                    ),
                    "claret_ATLAS_L_vt2.Stromb.quad.parquet": (
                        37714,
                        "2efe58b0419f731ced3fa5b12e8a08c8",
                    ),
                    "claret_ATLAS_L_vt2.Stromu.linear.parquet": (
                        21793,
                        "848b92367dae30c46d90876914683bf4",
                    ),
                    "claret_ATLAS_L_vt2.Stromu.quad.parquet": (
                        37329,
                        "0db44414be73e83ee07daba60cdcf540",
                    ),
                    "claret_ATLAS_L_vt2.Stromv.linear.parquet": (
                        21455,
                        "db3e958e35e783667982ef14058fea4c",
                    ),
                    "claret_ATLAS_L_vt2.Stromv.quad.parquet": (
                        39690,
                        "abbaedde7b2910d6e185f600cc599fdc",
                    ),
                    "claret_ATLAS_L_vt2.Stromy.linear.parquet": (
                        20790,
                        "42333bf361c33c5ddec463909b2f5a43",
                    ),
                    "claret_ATLAS_L_vt2.Stromy.quad.parquet": (
                        35789,
                        "9d064f461c14ff4185ee7f9643bf60fa",
                    ),
                    "claret_ATLAS_L_vt2.TESS.quad.parquet": (
                        34449,
                        "360b9c3f80ccf40e149aaea96883b669",
                    ),
                    "claret_ATLAS_L_vt2.U.linear.parquet": (
                        21924,
                        "eac142cb90356d1447ccbde892a9e66c",
                    ),
                    "claret_ATLAS_L_vt2.U.quad.parquet": (
                        38363,
                        "23e5393095ca700fbdee1f650f137a2d",
                    ),
                    "claret_ATLAS_L_vt2.V.linear.parquet": (
                        21067,
                        "23be6b7f4c8eb076472c690f115693d8",
                    ),
                    "claret_ATLAS_L_vt2.V.quad.parquet": (
                        37707,
                        "16d552971099ca2ef27edb4f37d2024b",
                    ),
                }
            ),
        ),
        # The limb-darkening tables EXOZIPPy generates from the PHOENIX-ACES
        # specific intensities (models/PHOENIX/generate_PHOENIX_LD_Tables.py),
        # one file per facility and law, flattened as {FACILITY}.{law}.ld.parquet.
        # Consumer: models/PHOENIX/ld_tables.py (fetched per facility on first
        # use, via components/band/ldgrid.py).
        "phoenix_ld_tables": ZenodoRecord(
            record_id=25220296,
            concept_record_id=23522328,
            title=(
                "Limb-Darkening Coefficient Grids for EXOZIPPy from PHOENIX "
                "specific intensities"
            ),
            creators=("Eastman, Jason", "Sandhaus, Phoebe"),
            citation_key="Eastman:2026ld",
            files=_pins(
                {
                    "2MASS.linear.ld.parquet": (
                        4382986,
                        "e1ddbb874743cff18e31c2c894f12ae1",
                    ),
                    "2MASS.quadratic.ld.parquet": (
                        8593989,
                        "1a8d545a2c18de1f6930d450e03b5eaa",
                    ),
                    "DECam.linear.ld.parquet": (
                        7189694,
                        "6fd59c0c550add47f2ff3a1944b44349",
                    ),
                    "DECam.quadratic.ld.parquet": (
                        14207932,
                        "82ca968aa22536c3632686e81a623d36",
                    ),
                    "Euclid.linear.ld.parquet": (
                        5786346,
                        "1318d3c2709bea04081ae01e1cc10d14",
                    ),
                    "Euclid.quadratic.ld.parquet": (
                        11400971,
                        "f5d883e1f0288b44aab3c34b29731771",
                    ),
                    "GAIA.linear.ld.parquet": (
                        8594115,
                        "a2f884908f1d1a99ff86f729cd53df3f",
                    ),
                    "GAIA.quadratic.ld.parquet": (
                        17017066,
                        "6f976ef3f5f2f3ebe88021a6352e821e",
                    ),
                    "GALEX.linear.ld.parquet": (
                        2979684,
                        "b442e2e983506021e8302adf8f788406",
                    ),
                    "GALEX.quadratic.ld.parquet": (
                        5787170,
                        "9dd4e57825acba94ca12436f447d4949",
                    ),
                    "Gemini.linear.ld.parquet": (
                        2979905,
                        "663ca00beda6b5fb95845f36863261cd",
                    ),
                    "Gemini.quadratic.ld.parquet": (
                        5787608,
                        "2d4494612b177f7fb1ca95a082263e52",
                    ),
                    "Generic.linear.ld.parquet": (
                        24031865,
                        "7e750ba0d8a32a0e904cc9187bf861b0",
                    ),
                    "Generic.quadratic.ld.parquet": (
                        47895469,
                        "048d904a095c41b1f00129043682d2f4",
                    ),
                    "HST.linear.ld.parquet": (
                        15612494,
                        "3dd6ee4859d243f0d6e7c9609121c09c",
                    ),
                    "HST.quadratic.ld.parquet": (
                        31055177,
                        "6bc14e3eb98c424db3fb963ec4bffd8f",
                    ),
                    "Keck.linear.ld.parquet": (
                        7189961,
                        "e98562d5e0bc2c73ee5181dd906d4c92",
                    ),
                    "Keck.quadratic.ld.parquet": (
                        14208490,
                        "c3da209dced4df7aa3bae0407265ba79",
                    ),
                    "Kepler.linear.ld.parquet": (
                        1576173,
                        "e53965024f8969c74ea877aa52ce2574",
                    ),
                    "Kepler.quadratic.ld.parquet": (
                        2979982,
                        "2f05f45fa54a1f25d6d615b6667196cf",
                    ),
                    "MANIFEST.txt": (
                        2414,
                        "82594a7726c214a426b9554daedd6708",
                    ),
                    "MOA.linear.ld.parquet": (
                        1576117,
                        "9a06787cd2f5bb659cd4841f460fa9af",
                    ),
                    "MOA.quadratic.ld.parquet": (
                        2979885,
                        "460a13918e6723a652485e892b43692f",
                    ),
                    "PAN-STARRS.linear.ld.parquet": (
                        5786066,
                        "0fb1ee8b445416dfa44c19fb05bdc1ba",
                    ),
                    "PAN-STARRS.quadratic.ld.parquet": (
                        11400395,
                        "e3247c74c8c2441cf88f7835455dd0c5",
                    ),
                    "Roman.linear.ld.parquet": (
                        11400139,
                        "5b541322f64308c9acf3f14f5c765296",
                    ),
                    "Roman.quadratic.ld.parquet": (
                        22629675,
                        "00a0d0a69814140264e412247b3db6ff",
                    ),
                    "SLOAN.linear.ld.parquet": (
                        7189546,
                        "4a6cd8babbd89d7a00f32ef55d1b94b4",
                    ),
                    "SLOAN.quadratic.ld.parquet": (
                        14207638,
                        "be8fe5faf1a16d7161b63420ad4bb318",
                    ),
                    "TESS.linear.ld.parquet": (
                        1576005,
                        "492f06ad839c2cf7e784226b2ffdb031",
                    ),
                    "TESS.quadratic.ld.parquet": (
                        2979665,
                        "100d9749c963dd75017337ad11f4e0c3",
                    ),
                    "TYCHO.linear.ld.parquet": (
                        8593629,
                        "d3cfc527d07a0d0719aded04cc0fec03",
                    ),
                    "TYCHO.quadratic.ld.parquet": (
                        17016083,
                        "ec96656a701d001bb9adb889fdac57be",
                    ),
                    "UKIRT.linear.ld.parquet": (
                        1576132,
                        "e023a442327552220c97507c20ac7ba7",
                    ),
                    "UKIRT.quadratic.ld.parquet": (
                        2979907,
                        "97114a905acdbfcb1c9a9c62675fcb50",
                    ),
                    "VISTA.linear.ld.parquet": (
                        7189786,
                        "d3f5c3878127c3e20da1b5da18987947",
                    ),
                    "VISTA.quadratic.ld.parquet": (
                        14208142,
                        "6e4abea2f4ebded62e98e272d32f18f2",
                    ),
                }
            ),
            superseded=MappingProxyType(
                {
                    "2MASS.linear.ld.parquet": (
                        "21f4e2538bf4bbce2928aec56e917741",
                    ),
                    "2MASS.quadratic.ld.parquet": (
                        "296aa5cb0d281444eb28275048abfb89",
                    ),
                    "Euclid.linear.ld.parquet": (
                        "5fb73f507c65bd971bd0c2dc67079150",
                    ),
                    "Euclid.quadratic.ld.parquet": (
                        "7ff5482bd898193d6a176a5e082efc84",
                    ),
                    "GAIA.linear.ld.parquet": (
                        "deca6a3b4053d7ccfd37fe1973a285de",
                    ),
                    "GAIA.quadratic.ld.parquet": (
                        "713c3ebed2d42b20657b8c3f77f6359a",
                    ),
                    "GALEX.linear.ld.parquet": (
                        "71831d82908afb447ba4e33a3e3bbf24",
                    ),
                    "GALEX.quadratic.ld.parquet": (
                        "3965b4110a68026dac0cfab7859df74f",
                    ),
                    "Gemini.linear.ld.parquet": (
                        "0f66ea266b3ca2765c7fe87d807a25e1",
                    ),
                    "Gemini.quadratic.ld.parquet": (
                        "9e99d2f2a0f9c2c84ec2b5a22e4e6519",
                    ),
                    "Generic.linear.ld.parquet": (
                        "7a55091e866c777bfd97e79ab2231495",
                    ),
                    "Generic.quadratic.ld.parquet": (
                        "189d6572238d56da02fa9488b39ceecc",
                    ),
                    "Keck.linear.ld.parquet": (
                        "2dfc6816257fcd08a26d4a70e47341a0",
                    ),
                    "Keck.quadratic.ld.parquet": (
                        "68c814123f9dac4daab53e594c233454",
                    ),
                    "Kepler.linear.ld.parquet": (
                        "1e796c4856682617f4b573ad967c6b6f",
                    ),
                    "Kepler.quadratic.ld.parquet": (
                        "397160f55c09ed885f68a08c8fe6f7bc",
                    ),
                    "MANIFEST.txt": ("e6ea1b84b2bffc130a221ce5f5828ffe",),
                    "PAN-STARRS.linear.ld.parquet": (
                        "483b69c42f674b3f32e7ad527aa0fb8f",
                    ),
                    "PAN-STARRS.quadratic.ld.parquet": (
                        "269333e4d72efec6163d66bc95dd23ad",
                    ),
                    "Roman.linear.ld.parquet": (
                        "fcec5bb65614f95349c6e0518df062aa",
                    ),
                    "Roman.quadratic.ld.parquet": (
                        "4d85c928a14197b2975f05018f241244",
                    ),
                    "SLOAN.linear.ld.parquet": (
                        "7106885ec766b6f9b157fe337e5e6f56",
                    ),
                    "SLOAN.quadratic.ld.parquet": (
                        "cee9b7a234d1326f98965cab6700c94f",
                    ),
                    "TESS.linear.ld.parquet": (
                        "28adb44377b3591c36138f024ab84bfe",
                    ),
                    "TESS.quadratic.ld.parquet": (
                        "7788e5f2e2902fbac2745eeb25aa3f4d",
                    ),
                    "TYCHO.linear.ld.parquet": (
                        "d345f87bee6732f903d3cd79c7192512",
                    ),
                    "TYCHO.quadratic.ld.parquet": (
                        "be724e28358cc2fe78b26035391677bd",
                    ),
                }
            ),
        ),
        # The processed BT-NextGen spectra at R = 20000 (step 1 of
        # models/NextGen/README.md; flux as float32), the input the
        # published BC tables were computed from.  ON DEMAND (ON_DEMAND
        # below): 3.3 GB that no prewarm fetches.  Consumer:
        # models/NextGen/bc_synthesis.py, which downloads it the first time
        # a fit needs a BC column the published tables lack.
        "nextgen_spectra_r20000": ZenodoRecord(
            record_id=24033825,
            concept_record_id=24033824,
            title=(
                "BT-NextGen (AGSS2009) Spectra Resampled to R = 20000 for "
                "EXOZIPPy"
            ),
            creators=("Eastman, Jason", "Sandhaus, Phoebe"),
            citation_key="Eastman:2026spectra",
            files=_pins(
                {
                    "MANIFEST.txt": (
                        797,
                        "4b5dabae26e007ef00e58e4c3ffeabd9",
                    ),
                    "feh+0.0.spectra.parquet": (
                        313708384,
                        "5a05803b5892fac97f69ee5d0cc3f751",
                    ),
                    "feh+0.3.spectra.parquet": (
                        328553989,
                        "9ea45558127215d35f4a05158017af6c",
                    ),
                    "feh+0.5.spectra.parquet": (
                        329234147,
                        "c9db367524952bb19975622379c3f336",
                    ),
                    "feh-0.5.spectra.parquet": (
                        310847234,
                        "f08342fca58afc8a08f6cb8574bf9ae0",
                    ),
                    "feh-1.0.spectra.parquet": (
                        310520748,
                        "e5ce3bc2b0d2b70f08796b3c1cd4e29f",
                    ),
                    "feh-1.5.spectra.parquet": (
                        308800664,
                        "5a76f04076c3656cfd2718a38ccffbe8",
                    ),
                    "feh-2.0.spectra.parquet": (
                        309580998,
                        "be9b9e08e44f88378ce629af42ed3d76",
                    ),
                    "feh-2.5.spectra.parquet": (
                        313174027,
                        "9fb6f030e4680a2540951846c5c32ced",
                    ),
                    "feh-3.0.spectra.parquet": (
                        320502692,
                        "d60698df521cd1dab897f2c56f74f75e",
                    ),
                    "feh-3.5.spectra.parquet": (
                        328020468,
                        "f4c521f1de3634d871cdff8b56e556ed",
                    ),
                    "feh-4.0.spectra.parquet": (
                        327898574,
                        "bd2c824d2b8cacda9978012347e84213",
                    ),
                    "wavelength.parquet": (
                        1284348,
                        "5e23d8b567f1b60ddae2b2382e013c37",
                    ),
                }
            ),
        ),
        # The R = 3000 runtime grid of the SED's fitted-R_V mode
        # (sed.fit_rv_dust; models/NextGen/runtime_spectra.py).  ON DEMAND:
        # 656 MB that only a fit_rv_dust fit reads.
        "nextgen_runtime_spectra": ZenodoRecord(
            record_id=24060411,
            concept_record_id=24060410,
            title=(
                "BT-NextGen (AGSS2009) Runtime Spectral Grid at R = 3000 for "
                "EXOZIPPy"
            ),
            creators=("Eastman, Jason", "Sandhaus, Phoebe"),
            citation_key=None,
            files=_pins(
                {
                    "MANIFEST.txt": (
                        133,
                        "23c9b27c624c6ad825cb9620b3159c50",
                    ),
                    "NextGen.R3000.logflux.npy": (
                        656473088,
                        "048992f8c51d37c00a6a549b542e61b8",
                    ),
                    "NextGen.R3000.meta.json": (
                        583655,
                        "841a32da36cb5659d1ef1357f488a901",
                    ),
                }
            ),
        ),
        # Zelakiewicz et al. (2025)'s UKIRT A_Ks / E(H-Ks) red-clump map of
        # the bulge (a third-party record, CC-BY-4.0).  Consumer:
        # utilities/mkdust.py, the dust-map prior tool.  ON DEMAND: only that
        # tool reads it.  Cited through the paper (Zelakiewicz:2025).
        "zelakiewicz2025_ukirt_extinction": ZenodoRecord(
            record_id=14919461,
            concept_record_id=14919460,
            title=(
                'Data for "A Near-Infrared Extinction and Reddening Map '
                'Towards the Galactic Bulge Using UKIRT"'
            ),
            creators=(
                "Zelakiewicz, Aiden",
                "Johnson, Samson",
                "Gaudi, B. Scott",
                "Bryden, Geoffrey",
                "Nataf, David",
                "Shvartzvald, Yossi",
            ),
            citation_key=None,
            files=_pins(
                {
                    "ukirt_map.csv": (
                        741243,
                        "910fea2e7f03de661cb8cc9acc22cd30",
                    ),
                }
            ),
        ),
        "phoenix_bc_tables": ZenodoRecord(
            record_id=25222594,
            concept_record_id=25222593,
            title=(
                "Bolometric Correction Grids for EXOZIPPy from PHOENIX-ACES "
                "spectra"
            ),
            creators=("Eastman, Jason", "Sandhaus, Phoebe"),
            citation_key=None,
            files=_pins(
                {
                    "2MASS.bc.parquet": (
                        4384126,
                        "860f3fed6b8bb3d13e844e3252150070",
                    ),
                    "DECam.bc.parquet": (
                        7191725,
                        "2d576950a18d8dd99c71080cdeca82a9",
                    ),
                    "Euclid.bc.parquet": (
                        5787938,
                        "0a0913b58a4293869cb1cbadcda3b579",
                    ),
                    "GAIA.bc.parquet": (
                        8596591,
                        "4c2206d0417175dc8c6e2d02e4f911bb",
                    ),
                    "GALEX.bc.parquet": (
                        2980429,
                        "14f905b6000454cea11c3451be9356f7",
                    ),
                    "Gemini.bc.parquet": (
                        2980649,
                        "c94a3a952ddceed0fddfa430b3d49d04",
                    ),
                    "Generic.bc.parquet": (
                        24039093,
                        "d07a781c4d1e0fbc014c2f51afc9ef24",
                    ),
                    "HST.bc.parquet": (
                        15617122,
                        "ac381ef00e442a53dc6e9edfde478c4c",
                    ),
                    "Keck.bc.parquet": (
                        7191995,
                        "5534feaf7578767af754ce91f9d11d09",
                    ),
                    "Kepler.bc.parquet": (
                        1576474,
                        "d831ce97a43e13c7348df62657abe023",
                    ),
                    "MANIFEST.txt": (
                        1050,
                        "31d06e9e1bbf7f8f8c5dcb0804cc9592",
                    ),
                    "MOA.bc.parquet": (
                        1576427,
                        "78ea057f37425104364fc20e0268683b",
                    ),
                    "PAN-STARRS.bc.parquet": (
                        5787670,
                        "427b6dabd51b5fc703963c68e5cf8461",
                    ),
                    "Roman.bc.parquet": (
                        11403475,
                        "708fc161a20fb1d365a57d7184067648",
                    ),
                    "SLOAN.bc.parquet": (
                        7191578,
                        "d8483fc59b29e19367c6123e448ee9b4",
                    ),
                    "TESS.bc.parquet": (
                        1576319,
                        "4088207de9fa7379a303e1c4df4d64c9",
                    ),
                    "TYCHO.bc.parquet": (
                        8596094,
                        "49c035a356923036b0fa89ab8c11627e",
                    ),
                    "UKIRT.bc.parquet": (
                        1576433,
                        "e8312e16707110dcb3835fcfbf508998",
                    ),
                    "VISTA.bc.parquet": (
                        7191836,
                        "716181e6b302ab892d2141629b0cc647",
                    ),
                }
            ),
        ),
    }
)

# Records fetched ONLY when a loader actually needs them, never by
# ``zenodo.fetch_every_record`` -- so neither the test suite's prewarm nor
# CI's download-cache step (scripts/zenodo_ci_cache.py) touches them.  For a
# record too large to fetch on every fresh machine "just in case": the 3.3 GB
# full-resolution spectra are read only to synthesize a BC column the
# published tables lack, which most fits never do.  An on-demand record still
# has an owner with a ``fetch_all()`` (the explicit pre-fetch for a machine
# that will run offline); only the automatic pre-fetch skips it.
ON_DEMAND: frozenset[str] = frozenset(
    {
        "nextgen_spectra_r20000",
        "nextgen_runtime_spectra",
        "zelakiewicz2025_ukirt_extinction",
        # Read only by a fit that selects the PHOENIX model (the SED file's
        # `model: PHOENIX`); NextGen is the default.
        "phoenix_bc_tables",
    }
)

# Records whose LOADER exists but which are not published yet: the name is
# reserved, ``record(name)`` raises RecordPendingError saying how the data
# is made, and nothing pre-fetches it.  Publishing one is the usual first
# version of a new record (``scripts/zenodo_publish.py pin --record <id>
# --name <key> --update-registry`` appends its RECORDS entry); then delete
# its line here and name its owner in OWNERS.  A name may not be in both
# (tests/test_zenodo_assets.py), so the registry cannot keep calling a
# published record pending.
PENDING: Mapping[str, str] = MappingProxyType({})


class RecordPendingError(LookupError):
    """The record is registered as PENDING: its loader exists, its data is
    not published yet."""


# The module that OWNS each record: the one whose loader reads its files, and
# whose module-level ``fetch_all()`` puts every file that loader reads into
# its default destination. ``zenodo.fetch_every_record`` drives the pre-fetch
# (the test suite's prewarm, CI's machine-cache step, an offline machine)
# from this table, so the set of records fetched is the set registered here
# by construction -- a record added to RECORDS without an owner raises,
# naming it, before anything is downloaded.
OWNERS: Mapping[str, str] = MappingProxyType(
    {
        "nextgen_spectra": "exozippy.components.sed.plot_spectra",
        "nextgen_bc_tables": "exozippy.models.NextGen.bc_tables",
        "mist_eep_grids": "exozippy.models.MIST.eep_grid",
        "claret_ld_tables": "exozippy.models.Claret.claret_tables",
        "phoenix_ld_tables": "exozippy.models.PHOENIX.ld_tables",
        "phoenix_bc_tables": "exozippy.models.PHOENIX.bc_tables",
        "nextgen_spectra_r20000": "exozippy.models.NextGen.bc_synthesis",
        "nextgen_runtime_spectra": "exozippy.models.NextGen.runtime_spectra",
        "zelakiewicz2025_ukirt_extinction": "exozippy.utilities.mkdust",
    }
)


def record(name: str) -> ZenodoRecord:
    """The record registered as `name`; raises KeyError naming it if
    unknown, RecordPendingError if it is PENDING (not published yet)."""
    if name in PENDING and name not in RECORDS:
        raise RecordPendingError(
            f"Zenodo record '{name}' is not published yet: it will hold "
            f"{PENDING[name]}."
        )
    if name not in RECORDS:
        raise KeyError(
            f"'{name}' is not a registered Zenodo record; registered: "
            f"{sorted(RECORDS)} (utilities/zenodo_assets.py)."
        )
    return RECORDS[name]


def file_pin(name: str, filename: str) -> dict:
    """``{"url", "size", "md5"}`` for one file, as ``fetch_assets`` takes it.

    A fresh dict on every call, so a caller can never mutate the registry.
    """
    rec = record(name)
    pin = rec.file(filename)
    return {"url": rec.file_url(filename), "size": pin.size, "md5": pin.md5}


def assets(name: str, filenames: Iterable[str] | None = None) -> dict:
    """``{filename: file_pin(...)}`` for `filenames` (default: every file)."""
    rec = record(name)
    names = sorted(rec.files) if filenames is None else list(filenames)
    return {f: file_pin(name, f) for f in names}

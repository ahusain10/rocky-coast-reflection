"""The 20 rocky-coast sites, their topobathy source, tide gauge and wave buoy.

Topobathymetric DEMs (no hydro-flattening) from the NOAA coastal lidar archive on AWS.
Windows are lon/lat boxes (WGS84/NAD83) unless 'utm' is given (x0, x1, y0, y1 in the UTM zone).
Tide: NOAA CO-OPS station id with a NAVD88 tie; or 'datum': (MSL, MHW) in m NAVD88 when fixed by hand.
Buoy: NOAA NDBC station for the wave climate.
"""
BASE = "https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/dem/"
DATASETS = {
    "ca_north": BASE + "CA_north_coned_DEM_2020_9181/CA_north_coned_DEM_2020_m9181_EPSG-3717.vrt",
    "ca_central": BASE + "CA_Central_CoNED_DEM_2017_8657/CA_Central_CoNED_DEM_2017_m8657_EPSG-3717.vrt",
    "ca_south": BASE + "CA_Southern_CoNED_DEM_2016_8658/CA_Southern_CoNED_DEM_2016_m8658_EPSG-26911.vrt",
    "oregon": BASE + "USACE_OR_Topobathy_DEM_2014_6282/USACE_OR_Topobathy_DEM_2014_m6282_EPSG-6318.vrt",
    "maine": BASE + "NGS_CoastalMaine_Topobathy_2022_10422/NGS_CoastalMaine_Topobathy_2022_m10422_EPSG-6348.vrt",
    "mass": BASE + "USACE_MA_Topobathy_DEM_2015_6261/USACE_MA_Topobathy_DEM_2015_m6261_EPSG-6318.vrt",
    "ri": BASE + "USACE_RI_Topobathy_DEM_2015_6206/USACE_RI_Topobathy_DEM_2015_m6206_EPSG-6318.vrt",
}
UTM_EPSG = {"ca_north": 26910, "ca_central": 26910, "ca_south": 26911, "oregon": 26910,
            "maine": 26919, "mass": 26919, "ri": 26919}

SITES = [
    # name, dataset, lon0, lon1, lat0, lat1, tide station, buoy, rock / setting
    dict(name="trinidad", ds="ca_north", lonlat=(-124.170, -124.120, 41.035, 41.075), tide="9418767", buoy="46022", rock="Franciscan Complex, headland and stacks"),
    dict(name="mendocino", ds="ca_north", utm=(429000, 432200, 4350950, 4356000), tide="9416841", buoy="46014", rock="Coastal belt sandstone and shale, marine-terrace cliffs and stacks"),
    dict(name="point_arena", ds="ca_north", lonlat=(-123.760, -123.700, 38.913, 38.956), tide="9416841", buoy="46014", rock="Miocene sandstone and shale, terrace cliffs"),
    dict(name="salt_point", ds="ca_north", lonlat=(-123.350, -123.310, 38.550, 38.585), tide="9415020", buoy="46013", rock="Paleocene to Eocene German Rancho sandstone, benches with tafoni"),
    dict(name="bodega_head", ds="ca_north", lonlat=(-123.085, -123.060, 38.295, 38.325), tide="9415020", buoy="46013", rock="Cretaceous quartz diorite, headland"),
    dict(name="point_reyes", ds="ca_north", lonlat=(-123.040, -122.970, 37.985, 38.000), tide="9415020", buoy="46013", rock="Cretaceous granodiorite and Paleocene conglomerate, headland"),
    dict(name="sea_ranch", ds="ca_north", lonlat=(-123.475, -123.435, 38.695, 38.730), tide="9416841", buoy="46014", rock="Gualala and German Rancho sandstones (Upper Cretaceous to Eocene), benches"),
    dict(name="davenport", ds="ca_central", lonlat=(-122.225, -122.180, 36.995, 37.030), tide="9413450", buoy="46012", rock="Miocene Santa Cruz Mudstone, cliffs and pocket coves"),
    dict(name="pigeon_point", ds="ca_central", lonlat=(-122.410, -122.370, 37.165, 37.200), tide="9413450", buoy="46012", rock="Upper Cretaceous Pigeon Point sandstone and conglomerate, low platform"),
    dict(name="monterey_pg", ds="ca_central", utm=(592000, 598400, 4050700, 4055700), tide="9413450", buoy="46042", rock="Cretaceous granodiorite and quartz diorite, intertidal platform"),
    dict(name="point_lobos", ds="ca_central", lonlat=(-121.965, -121.935, 36.505, 36.530), tide="9413450", buoy="46042", rock="Cretaceous granodiorite and Carmelo Formation conglomerate, coves"),
    dict(name="bigsur", ds="ca_central", utm=(603300, 606000, 4011000, 4015200), tide="9413450", buoy="46028", rock="Franciscan Complex, steep cliffs"),
    dict(name="montana_de_oro", ds="ca_central", lonlat=(-120.905, -120.870, 35.245, 35.285), tide="9412110", buoy="46011", rock="Miocene marine sandstone and shale, terrace bluffs"),
    dict(name="palos_verdes", ds="ca_south", lonlat=(-118.430, -118.370, 33.730, 33.780), tide="9410660", buoy="46222", rock="Miocene Monterey Formation, shale and volcanic rocks, cliffs and platform"),
    dict(name="la_jolla", ds="ca_south", lonlat=(-117.290, -117.260, 32.810, 32.855), tide="9410230", buoy="46225", rock="Upper Cretaceous sandstone and shale, including the Point Loma Formation, platform and pocket coves"),
    dict(name="acadia_schoodic", ds="maine", utm=(573000, 577000, 4908500, 4913300), datum=(-0.10, 1.51), buoy="44027", rock="Devonian granite, glacially scoured"),
    dict(name="pemaquid", ds="maine", lonlat=(-69.520, -69.495, 43.820, 43.850), tide="8418150", buoy="44007", rock="Bucksport Formation, metasedimentary ledges"),
    dict(name="cape_elizabeth", ds="maine", lonlat=(-70.215, -70.190, 43.550, 43.580), tide="8418150", buoy="44007", rock="Cape Elizabeth and Spring Point formations, metamorphic ledges"),
    dict(name="otter_cliffs", ds="maine", lonlat=(-68.200, -68.170, 44.300, 44.335), datum=(-0.10, 1.51), buoy="44027", rock="Devonian granite, cliffs and ledges"),
    dict(name="bold_coast", ds="maine", lonlat=(-67.160, -67.095, 44.685, 44.725), tide="8411060", buoy="44027", rock="Silurian volcanic and gabbroic rocks, high cliffs"),
]

# Spare and excluded sites
SPARE = [
    # excluded: 33-71% of the MHW coastline runs through surf-zone data gaps (qa_gaps.py)
    dict(name="cape_arago", ds="oregon", lonlat=(-124.410, -124.370, 43.295, 43.335), tide="9432780", buoy="46229", rock="Eocene sandstone (tilted beds); headland [EXCLUDED: surf-zone gaps]"),
    dict(name="yaquina_head", ds="oregon", lonlat=(-124.092, -124.065, 44.671, 44.683), tide="9435380", buoy="46050", rock="Miocene basalt headland [EXCLUDED: surf-zone gaps]"),
    dict(name="cape_perpetua", ds="oregon", lonlat=(-124.125, -124.095, 44.270, 44.315), tide="9435380", buoy="46050", rock="Eocene basalt (Yachats); surge channels [EXCLUDED: surf-zone gaps]"),
    dict(name="newport_ri", ds="ri", lonlat=(-71.310, -71.285, 41.455, 41.480), tide="8452660", buoy="44097", rock="Pennsylvanian phyllite/schist; cliff walk (dropped: RI 2015 topobathy has no data in this window)"),
    dict(name="cape_ann", ds="mass", lonlat=(-70.635, -70.605, 42.665, 42.695), tide="8443970", buoy="44013", rock="Cape Ann granite; ledges (dropped: MA topobathy swath barely covers it)"),
]

# -*- coding: utf-8 -*-
"""
Created on Fri Aug 16 19:30:14 2024

@author: ASUS
"""


import ephem

# 创建一个观察者对象，设置武汉市的经纬度
observer = ephem.Observer()
observer.lat = '30.5928'  # 武汉纬度
observer.lon = '114.3055' # 武汉经度

# 初始化一个空列表来存储方位角
sunrise_azimuths = []

# 计算一年中的日出方位角
for month in range(1, 13):  # 从1月到12月
    observer.date = f'2024/{month}/15'  # 设置日期
    sunrise = observer.next_rising(ephem.Sun())
    observer.date = sunrise
    sun = ephem.Sun(observer)
    azimuth = sun.az  # 获取太阳的方位角（弧度）
    azimuth_degrees = azimuth * 180 / ephem.pi  # 转换为度
    sunrise_azimuths.append(azimuth_degrees)

A1=sunrise_azimuths


import ephem
import datetime

# 武汉的纬度和经度
lat = '30.5928'
lon = '114.3055'

# 创建一个观察者对象
observer = ephem.Observer()
observer.lat = lat
observer.lon = lon

# 计算每个月15号的最大太阳仰角
for month in range(1, 13):
    # 设置日期为每个月15号
    observer.date = datetime.datetime(2023, month, 15)
    
    # 计算太阳在中天时的仰角
    sun = ephem.Sun(observer)
    sun.compute(observer)
    altitude = sun.alt  # 太阳仰角（弧度）
    
    # 打印结果
    print(f"On {observer.date} {altitude * 180 / ephem.pi:.2f} degrees")






from astropy.coordinates import get_sun, AltAz
from astropy.time import Time
from astropy import coordinates as coord

# 设置观察者位置（武汉市经纬度）
observer_location = coord.EarthLocation(lat=30.5928, lon=114.3055)

# 设置观测时间
obs_time = Time('2024-06-21T00:00:00')  # 夏至日

# 计算太阳的位置
sun = get_sun(obs_time)
altaz_frame = AltAz(obstime=obs_time, location=observer_location)
sun_altaz = sun.transform_to(altaz_frame)

print(f'太阳高度角: {sun_altaz.alt.deg:.2f} 度')
print(f'太阳方位角: {sun_altaz.az.deg:.2f} 度')

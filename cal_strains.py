import numpy as np
from scipy.interpolate import griddata
from scipy.spatial import Voronoi, voronoi_plot_2d
import matplotlib.pyplot as plt

# 读取GPS速度数据
def read_gps_data(file_path):
    data = np.loadtxt(file_path)
    lon = data[:, 0]  # 经度
    lat = data[:, 1]  # 纬度
    Ve = data[:, 2]   # 东向速度
    Vn = data[:, 3]   # 北向速度
    return lon, lat, Ve, Vn

# 自然邻域插值
def natural_neighbor_interpolation(lon, lat, Ve, Vn, grid_resolution=0.1):
    # 创建插值网格
    grid_lon = np.linspace(min(lon), max(lon), int((max(lon) - min(lon)) / grid_resolution))
    grid_lat = np.linspace(min(lat), max(lat), int((max(lat) - min(lat)) / grid_resolution))
    grid_lon, grid_lat = np.meshgrid(grid_lon, grid_lat)

    # 自然邻域插值
    points = np.vstack((lon, lat)).T
    Ve_interp = griddata(points, Ve, (grid_lon, grid_lat), method='nearest')
    Vn_interp = griddata(points, Vn, (grid_lon, grid_lat), method='nearest')

    return grid_lon, grid_lat, Ve_interp, Vn_interp

# 计算剪切应变率
def calculate_shear_strain_rate(grid_lon, grid_lat, Ve_interp, Vn_interp):
    # 计算速度梯度
    dVedx, dVedy = np.gradient(Ve_interp)
    dVndx, dVndy = np.gradient(Vn_interp)

    # 计算剪切应变率
    shear_strain_rate = 0.5 * (dVedy + dVndx)

    # 找到最大剪切应变率的位置
    max_shear_strain_rate = np.max(shear_strain_rate)
    max_index = np.unravel_index(np.argmax(shear_strain_rate), shear_strain_rate.shape)
    max_lon = grid_lon[max_index]
    max_lat = grid_lat[max_index]

    return shear_strain_rate, max_shear_strain_rate, max_lon, max_lat

# 主程序
def main():
    # 读取GPS数据
    file_path = 'gps_velocity.txt'  # 替换为你的文件路径
    lon, lat, Ve, Vn = read_gps_data(file_path)

    # 自然邻域插值
    grid_lon, grid_lat, Ve_interp, Vn_interp = natural_neighbor_interpolation(lon, lat, Ve, Vn, grid_resolution=0.1)

    # 计算剪切应变率
    shear_strain_rate, max_shear_strain_rate, max_lon, max_lat = calculate_shear_strain_rate(grid_lon, grid_lat, Ve_interp, Vn_interp)

    # 输出最大剪切应变率
    print(f"最大剪切应变率: {m:.6f}")
    print(f"位置: 经度 {max_lon:.6f}, 纬度 {max_lat:.6f}")

    # 可视化
    plt.figure(figsize=(10, 6))
    plt.scatter(lon, lat, c=Ve, cmap='viridis', label='GPS站点')
    plt.contourf(grid_lon, grid_lat, shear_strain_rate, levels=50, cmap='plasma')
    plt.colorbar(label='剪切应变率')
    plt.scatter(max_lon, max_lat, c='red', marker='x', label='最大剪切应变率')
    plt.legend()
    plt.xlabel('经度')
    plt.ylabel('纬度')
    plt.title('剪切应变率分布')
    plt.show()

if __name__ == "__main__":
    main()
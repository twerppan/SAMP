import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import curve_fit
import warnings
from matplotlib.ticker import ScalarFormatter
import os
warnings.filterwarnings('ignore')

# 设置中文字体（如果需要显示中文）
# plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams.update({'font.size': 24})


def plot_fit_on_ax(ax, result, display_name=None):
    """
    在给定的 Axes 上绘制拟合结果
    result 为 load_and_fit 返回的字典，包含 'x', 'y', 'x_fit', 'y_fit', 'mask', 'equation', 'r_squared', 'fit_type' 等
    """
    # 绘制所有原始数据点（灰色，透明度低）
    # ax.scatter(result['x'], result['y'], alpha=0.3, label='All data', color='gray', s=60, zorder=1)

    # 绘制用于拟合的数据点（高亮）
    ax.scatter(result['x'][result['mask']], result['y'][result['mask']],
               alpha=0.7, label='Fitted data', color='green', s=80, zorder=2)

    # 绘制拟合曲线
    ax.plot(result['x_fit'], result['y_fit'], 'r-', linewidth=3, label='Fitting curve', zorder=3)

    # 设置标签和标题
    ax.set_xlabel('Data volume', fontsize=24)
    ax.set_ylabel('Total Power (mW)', fontsize=24)
    ax.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
    ax.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))

    # 调整坐标轴偏移文本位置
    ax.xaxis.get_offset_text().set_x(1.0)
    ax.xaxis.get_offset_text().set_y(0.8)
    ax.yaxis.get_offset_text().set_x(-0.07)
    ax.yaxis.get_offset_text().set_y(0.8)

    # 显示文件名或自定义名称
    if display_name is None:
        display_name = os.path.splitext(os.path.basename(result['filename']))[0]
    ax.text(0.5, 0.95, display_name, transform=ax.transAxes,
            ha='center', va='top', fontsize=24,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", edgecolor="gray", alpha=0.9))

    # 拟合方程和R²放在左上角
    ax.text(0.05, 0.8, f'R² = {result["r_squared"]:.4f}',
            transform=ax.transAxes, fontsize=20,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    # 图例移至左下角
    ax.legend(fontsize=20, loc='lower right')
    ax.grid(True, alpha=0.3, linestyle='--')


def load_and_fit(filename, x_col, y_col, fit_type='linear', plot=True, title=None, ax=None):
    """
    加载CSV文件并拟合x和y之间的关系
    如果 ax 不为 None，则在指定的 Axes 上绘图；否则创建新图。
    返回包含拟合结果和绘图数据的字典。
    """
    try:
        df = pd.read_csv(filename)
        if x_col not in df.columns or y_col not in df.columns:
            print(f"错误: 列 '{x_col}' 或 '{y_col}' 不在文件 {filename} 中")
            print(f"可用的列: {list(df.columns)}")
            return None

        data = df[[x_col, y_col]].dropna()
        x = data[x_col].values
        y = data[y_col].values

        if len(x) == 0:
            print(f"警告: 文件 {filename} 中没有有效数据")
            return None

        print(f"\n{'=' * 60}")
        print(f"文件: {filename}")
        print(f"X列: {x_col} (共 {len(x)} 个数据点)")
        print(f"Y列: {y_col}")
        print(f"拟合类型: {fit_type}")
        print(f"{'=' * 60}")

        # 数据统计
        print(f"X统计: 最小值={x.min():.2f}, 最大值={x.max():.2f}, 均值={x.mean():.2f}")
        print(f"Y统计: 最小值={y.min():.2f}, 最大值={y.max():.2f}, 均值={y.mean():.2f}")

        # 选择拟合函数
        if fit_type == 'linear':
            slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
            x_fit = np.linspace(x.min(), x.max(), 100)
            y_fit = slope * x_fit + intercept
            y_pred = slope * x + intercept
            equation = f"y = {slope:.2e}x + {intercept:.2e}"
            r_squared = r_value ** 2
            mask = np.ones(len(x), dtype=bool)  # 线性拟合使用所有点

            print(f"\n线性拟合结果:")
            print(f"斜率 (a): {slope:.10f}")
            print(f"截距 (b): {intercept:.10f}")
            print(f"R^2值: {r_squared:.10f}")
            print(f"R值 (相关系数): {r_value:.10f}")
            print(f"P值: {p_value:.10f}")

        elif fit_type == 'power':
            def power_func(x, a, b, c):
                return a * x ** b + c
            mask = (x > 0)
            if mask.sum() < 3:
                print("警告: 正数数据点不足，无法进行幂律拟合")
                return None
            try:
                params, covariance = curve_fit(power_func, x[mask], y[mask], p0=[1, 1, 0], maxfev=5000)
                a, b, c = params
                x_fit = np.linspace(x[mask].min(), x[mask].max(), 100)
                y_fit = power_func(x_fit, a, b, c)
                y_pred = power_func(x[mask], a, b, c)
                equation = f"y = {a:.2e} * x^{b:.2e} + {c:.2e}"
                residuals = y[mask] - y_pred
                ss_res = np.sum(residuals ** 2)
                ss_tot = np.sum((y[mask] - np.mean(y[mask])) ** 2)
                r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

                print(f"\n幂律拟合结果 (带常数项):")
                print(f"系数 a: {a:.30f}")
                print(f"指数 b: {b:.10f}")
                print(f"常数项 c: {c:.6f}")
                print(f"R^2值: {r_squared:.6f}")
            except Exception as e:
                print(f"幂律拟合失败: {str(e)}")
                return None

        elif fit_type == 'exponential':
            def exp_func(x, a, b, c):
                return a * np.exp(b * x) + c
            mask = ~np.isnan(x) & ~np.isnan(y)
            if mask.sum() < 3:
                print("警告: 数据点不足，无法进行指数拟合")
                return None
            try:
                params, covariance = curve_fit(exp_func, x[mask], y[mask], p0=[1, 0.01, 0], maxfev=5000)
                a, b, c = params
                x_fit = np.linspace(x[mask].min(), x[mask].max(), 100)
                y_fit = exp_func(x_fit, a, b, c)
                y_pred = exp_func(x[mask], a, b, c)
                equation = f"y = {a:.2e} * exp({b:.2e} * x) + {c:.2e}"
                residuals = y[mask] - y_pred
                ss_res = np.sum(residuals ** 2)
                ss_tot = np.sum((y[mask] - np.mean(y[mask])) ** 2)
                r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

                print(f"\n指数拟合结果 (带常数项):")
                print(f"系数 a: {a:.30f}")
                print(f"指数 b: {b:.10f}")
                print(f"常数项 c: {c:.6f}")
                print(f"R^2值: {r_squared:.6f}")
            except Exception as e:
                print(f"指数拟合失败: {str(e)}")
                return None

        elif fit_type == 'log':
            def log_func(x, a, b):
                return a * np.log(x) + b
            mask = (x > 0)
            if mask.sum() < 2:
                print("警告: 正数x值数据点不足，无法进行对数拟合")
                return None
            try:
                params, covariance = curve_fit(log_func, x[mask], y[mask], p0=[1, 0], maxfev=5000)
                a, b = params
                x_fit = np.linspace(x[mask].min(), x[mask].max(), 100)
                y_fit = log_func(x_fit, a, b)
                y_pred = log_func(x[mask], a, b)
                equation = f"y = {a:.2e} * ln(x) + {b:.2e}"
                residuals = y[mask] - y_pred
                ss_res = np.sum(residuals ** 2)
                ss_tot = np.sum((y[mask] - np.mean(y[mask])) ** 2)
                r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

                print(f"\n对数拟合结果:")
                print(f"系数 a: {a:.30f}")
                print(f"常数项 b: {b:.10f}")
                print(f"R^2值: {r_squared:.6f}")
            except Exception as e:
                print(f"对数拟合失败: {str(e)}")
                return None
        else:
            print(f"错误: 不支持的拟合类型 '{fit_type}'")
            return None

        # 构建结果字典
        result = {
            'filename': filename,
            'x_col': x_col,
            'y_col': y_col,
            'fit_type': fit_type,
            'equation': equation,
            'r_squared': r_squared,
            'data_points': len(x),
            'x': x,
            'y': y,
            'x_fit': x_fit,
            'y_fit': y_fit,
            'mask': mask,
        }

        # 绘图
        if plot:
            if ax is None:
                fig, ax = plt.subplots(figsize=(14, 6))
            plot_fit_on_ax(ax, result, title)
            if ax is None:  # 如果是新建的图，则保存并显示
                plt.tight_layout()
                plt.subplots_adjust(top=0.94, bottom=0.15, left=0.1, right=0.98)
                plt.savefig(f'{filename}.pdf')
                plt.show()

        return result

    except FileNotFoundError:
        print(f"错误: 文件 {filename} 未找到")
        return None
    except Exception as e:
        print(f"处理文件 {filename} 时发生错误: {str(e)}")
        return None


def find_best_fit(filename, x_col, y_col, plot_best=True, print_details=True):
    """
    尝试多种拟合方法，找到最佳拟合
    如果 plot_best 为 True，则绘制最佳拟合图（使用默认的 figure 创建模式）；
    如果为 False，则只返回最佳拟合结果字典（不绘图）。
    """
    if print_details:
        print(f"\n{'#' * 60}")
        print(f"寻找 {filename} 的最佳拟合模型")
        print(f"{'#' * 60}")

    try:
        df = pd.read_csv(filename)
        data = df[[x_col, y_col]].dropna()
        x = data[x_col].values
        y = data[y_col].values

        if len(x) < 3:
            print("数据点不足，无法进行多种拟合比较")
            return None

        results = []
        fit_types = ['linear', 'power', 'exponential', 'log']

        for fit_type in fit_types:
            if print_details:
                print(f"\n尝试 {fit_type} 拟合...")
            result = load_and_fit(filename, x_col, y_col, fit_type=fit_type, plot=False)
            if result:
                results.append(result)

        if results:
            results.sort(key=lambda x: x['r_squared'], reverse=True)
            best = results[0]

            if print_details:
                print(f"\n{'=' * 60}")
                print("拟合结果比较 (按R^2值排序):")
                print(f"{'=' * 60}")
                for i, res in enumerate(results):
                    print(f"{i+1}. {res['fit_type']}: R^2 = {res['r_squared']:.10f}, 公式: {res['equation']}")
                print(f"\n最佳拟合: {best['fit_type']} (R^2 = {best['r_squared']:.10f})")

            if plot_best:
                # 重新调用 load_and_fit 以绘图，使用最佳拟合类型
                best_plot = load_and_fit(filename, x_col, y_col, fit_type=best['fit_type'],
                                         plot=True, title=f"最佳拟合: {best['fit_type']}")
                # 返回的结果仍然用 best 对象（不含绘图数据），但绘图对象可以忽略
                return best
            else:
                # 确保 best 中包含 x, y, x_fit, y_fit 等数据（因为上面调用 load_and_fit(plot=False) 时已经包含）
                return best
        else:
            if print_details:
                print("没有成功的拟合")
            return None

    except Exception as e:
        print(f"错误: {str(e)}")
        return None


def main():
    print("开始分析CSV文件的数据关系...")

    print("请选择分析模式:")
    print("1. 直接进行指定类型的拟合")
    print("2. 寻找最佳拟合模型（左右子图展示）")
    mode = input("请输入选择 (1 或 2): ").strip()

    if mode == '1':
        # 直接拟合模式（保持原有功能）
        print("\n" + "=" * 80)
        print("直接拟合模式")
        print("=" * 80)

        filename = input("请输入CSV文件名 (例如: power_data/power_flops_orinnano.csv): ").strip()
        x_col = input("请输入X轴列名: ").strip()
        y_col = input("请输入Y轴列名: ").strip()
        fit_type = input("请输入拟合类型 (linear, power, exponential, log): ").strip().lower()

        valid_types = ['linear', 'power', 'exponential', 'log']
        if fit_type not in valid_types:
            print(f"错误: 拟合类型必须是 {valid_types} 之一")
            return

        result = load_and_fit(filename, x_col, y_col, fit_type=fit_type, plot=True)
        if result:
            print(f"\n拟合完成!")
            print(f"方程: {result['equation']}")
            print(f"R^2值: {result['r_squared']:.10f}")

    elif mode == '2':
        # 最佳拟合模式，将两个数据集的拟合结果左右并排显示
        print("\n" + "=" * 80)
        print("最佳拟合寻找模式（左右子图）")
        print("=" * 80)

        # 定义两个数据集的信息（文件路径、X列、Y列、显示名称）
        datasets = [
            {
                'file': 'power_data2/Orin Nano.csv',
                'x_col': 'actual_flops',
                'y_col': 'total_power_mW',
                'name': 'Orin Nano'
            },
            {
                'file': 'power_data2/Orin NX.csv',
                'x_col': 'actual_flops',
                'y_col': 'total_power_mW',
                'name': 'Orin NX'
            }
        ]

        best_results = []
        for ds in datasets:
            print(f"\n分析 {ds['name']} ...")
            result = find_best_fit(ds['file'], ds['x_col'], ds['y_col'], plot_best=False, print_details=True)
            if result:
                # 添加显示名称到结果中
                result['display_name'] = ds['name']
                best_results.append(result)
            else:
                print(f"警告: {ds['name']} 拟合失败，跳过")

        if len(best_results) == 2:
            # 创建左右子图，共享Y轴
            fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)  # 宽度从12减到10，更紧凑
            for ax, res in zip(axes, best_results):
                plot_fit_on_ax(ax, res, display_name=res['display_name'])

            # 右侧子图不需要Y轴标签（因为共享）
            axes[1].set_ylabel('')

            # 调整子图间距和边距
            plt.subplots_adjust(wspace=0.05, left=0.10, right=0.97, top=0.92, bottom=0.18)

            # 保存和显示
            plt.savefig('combined_fits.pdf')
            plt.show()
            # 保存汇总结果
            summary = []
            for res in best_results:
                summary.append({
                    'Device': res['display_name'],
                    'Best Fit': res['fit_type'],
                    'Equation': res['equation'],
                    'R^2': res['r_squared']
                })
            summary_df = pd.DataFrame(summary)
            print("\n最佳拟合结果汇总:")
            print(summary_df.to_string(index=False))
            summary_df.to_csv('fitting_results_combined.csv', index=False, encoding='utf-8-sig')
            print("\n详细拟合结果已保存到: fitting_results_combined.csv")
        else:
            print("未能成功获得两个数据集的拟合结果，无法生成左右子图。")

    else:
        print("错误: 请输入1或2来选择分析模式")


if __name__ == "__main__":
    main()
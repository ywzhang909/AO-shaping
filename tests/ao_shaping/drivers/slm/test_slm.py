"""Santec SLM-200 驱动测试模块

测试 SLM 驱动的基本功能，包括设备连接、波长设置、相位图显示等。
"""

import numpy as np
import pytest

from ao_shaping.drivers.slm.santec import FLAGS_RATE120, Santec, VideoMode

pytestmark = pytest.mark.hardware


@pytest.fixture
def slm():
    """创建并返回一个已初始化的 SLM 实例"""
    return Santec(slm_number=1, shift_x=100, shift_y=-110)


@pytest.fixture
def open_slm(slm) -> Santec:
    """创建并返回一个已打开的 SLM 实例"""
    slm.open()
    return slm


class TestSLMConstants:
    """测试 SLM 常量定义"""

    def test_video_mode_enum(self):
        """测试 VideoMode 枚举"""
        assert VideoMode.Memory == 0
        assert VideoMode.DVI == 1

    def test_class_constants(self):
        """测试类级别常量"""
        assert Santec.Pixel_Size_um == 7.8
        assert Santec.Pitch_um == 8
        assert Santec.Panel_Res == (1920, 1200)
        assert Santec.Gray_Scale_bits == 10
        assert Santec.MAX_GRAYSCALE_VALUE == 1023


class TestSLMInitialization:
    """测试 SLM 初始化功能"""

    def test_valid_slm_number(self):
        """测试有效的 SLM 编号"""
        for num in range(1, 9):
            slm = Santec(slm_number=num)
            assert slm.slm_number == num
            assert not slm.is_open

    def test_default_parameters(self):
        """测试默认参数"""
        slm = Santec()
        assert slm.slm_number == 1
        assert slm.wavelength is None
        assert slm.flags == 0  # 不使用 120Hz

    def test_120hz_flag(self):
        """测试 120Hz 刷新率标志"""
        slm = Santec(use_120hz=True)
        assert slm.flags == FLAGS_RATE120

    def test_custom_parameters(self):
        """测试自定义参数"""
        slm = Santec(slm_number=2, wavelength=532, use_120hz=True)
        assert slm.slm_number == 2
        assert slm.wavelength == 532
        assert slm.flags == FLAGS_RATE120

    def test_str_representation_closed(self, slm):
        """测试字符串表示（未连接状态）"""
        repr_str = repr(slm)
        assert "编号=1" in repr_str
        assert "状态=未连接" in repr_str
        assert "波长=Nonenm" in repr_str

    def test_video_mode_as_int(self):
        """测试 video_mode 作为整数传入"""
        slm = Santec(slm_number=1, video_mode=0)
        assert slm.video_mode == 0
        slm2 = Santec(slm_number=1, video_mode=1)
        assert slm2.video_mode == 1

    def test_video_mode_as_enum(self):
        """测试 video_mode 作为枚举传入"""
        slm = Santec(slm_number=1, video_mode=VideoMode.Memory)
        assert slm.video_mode == 0
        slm2 = Santec(slm_number=1, video_mode=VideoMode.DVI)
        assert slm2.video_mode == 1


class TestSLMOpenClose:
    """测试 SLM 打开和关闭功能"""

    @pytest.mark.hardware
    def test_open_success(self, slm):
        """测试成功打开设备"""
        assert not slm.is_open
        slm.open()
        assert slm.is_open

    def test_open_already_open(self, open_slm):
        """测试重复打开已连接的设备"""
        open_slm.open()  # 再次打开不应报错
        assert open_slm.is_open

    def test_close_success(self, open_slm):
        """测试成功关闭设备"""
        assert open_slm.is_open
        open_slm.close()
        assert not open_slm.is_open

    def test_close_not_open(self, slm):
        """测试关闭未打开的设备"""
        slm.close()  # 不应抛出异常
        assert not slm.is_open

    def test_context_manager(self, slm):
        """测试上下文管理器"""
        with slm as s:
            assert s.is_open
            assert s == slm
        assert not slm.is_open

    def test_str_representation_open(self, open_slm):
        """测试字符串表示（已连接状态）"""
        repr_str = repr(open_slm)
        assert "编号=1" in repr_str
        assert "状态=已连接" in repr_str


class TestWavelengthSetting:
    """测试波长设置功能"""

    @pytest.mark.hardware
    def test_set_wavelength_success(self, open_slm):
        """测试成功设置波长"""
        open_slm.set_wavelength(532)
        assert open_slm.wavelength == 532

    def test_set_wavelength_without_save(self, open_slm):
        """测试设置波长但不保存"""
        open_slm.set_wavelength(800, save_to_device=False)

    def test_set_wavelength_not_open(self, slm):
        """测试在未打开设备时设置波长"""
        with pytest.raises(RuntimeError, match="SLM设备未打开"):
            slm.set_wavelength(532)

    def test_set_wavelength_boundary_values(self, open_slm):
        """测试波长边界值"""
        open_slm.set_wavelength(450)
        assert open_slm.wavelength == 450
        open_slm.set_wavelength(1600)
        assert open_slm.wavelength == 1600


class TestDisplayMemory:
    """测试显示内存功能"""

    @pytest.mark.hardware
    def test_display_memory_success(self, open_slm):
        """测试成功显示内存"""
        open_slm._display_memory(1)

    def test_display_memory_invalid_number(self, open_slm):
        """测试无效的内存编号"""
        with pytest.raises(ValueError, match="内存编号必须在1-128之间"):
            open_slm._display_memory(0)
        with pytest.raises(ValueError, match="内存编号必须在1-128之间"):
            open_slm._display_memory(129)

    def test_display_memory_not_open(self, slm):
        """测试未打开设备时显示内存"""
        with pytest.raises(RuntimeError, match="SLM设备未打开"):
            slm._display_memory(1)


class TestGrayscale:
    """测试灰度设置功能"""

    @pytest.mark.hardware
    def test_set_grayscale_success(self, open_slm):
        """测试成功设置灰度值"""
        open_slm.set_grayscale(512)
        open_slm.set_grayscale(0)
        open_slm.set_grayscale(1023)

    def test_set_grayscale_not_open(self, slm):
        """测试未打开设备时设置灰度"""
        with pytest.raises(RuntimeError, match="SLM设备未打开"):
            slm.set_grayscale(512)


class TestGetWavelengthInfo:
    """测试获取波长信息功能"""

    @pytest.mark.hardware
    def test_get_wavelength_info_success(self, open_slm):
        """测试成功获取波长信息"""
        wavelength, max_grayscale = open_slm.get_wavelength_info()
        assert isinstance(wavelength, int)
        assert isinstance(max_grayscale, int)
        assert wavelength > 0
        assert max_grayscale == 1023  # 固定 2π = 1023

    def test_get_wavelength_info_not_open(self, slm):
        """测试未打开设备时获取波长信息"""
        with pytest.raises(RuntimeError, match="SLM设备未打开"):
            slm.get_wavelength_info()


class TestPhaseWriting:
    """测试相位写入功能"""

    @pytest.mark.hardware
    def test_write_phase_success(self, open_slm):
        """测试成功写入相位数据"""
        phase = np.zeros((1080, 1920), dtype=np.uint16)
        open_slm._write_phase(phase, memory_number=1)

    def test_write_phase_invalid_memory_number(self, open_slm):
        """测试无效的内存编号"""
        phase = np.zeros((1080, 1920), dtype=np.uint16)
        with pytest.raises(ValueError, match="内存编号必须在1-128之间"):
            open_slm._write_phase(phase, memory_number=0)
        with pytest.raises(ValueError, match="内存编号必须在1-128之间"):
            open_slm._write_phase(phase, memory_number=129)

    def test_write_phase_wrong_dtype(self, open_slm):
        """测试错误的数据类型自动转换为 uint16"""
        phase = np.zeros((1080, 1920), dtype=np.float32)
        open_slm._write_phase(phase)  # 应自动转换，不抛出异常

    def test_write_phase_wrong_dimensions(self, open_slm):
        """测试错误的数据维度"""
        phase = np.zeros((1080,), dtype=np.uint16)
        with pytest.raises(ValueError, match="相位数据必须是2D数组"):
            open_slm._write_phase(phase)


class TestPhasePatternGeneration:
    """测试相位图案生成功能（参考 notebooks/slm_test.py）"""

    @pytest.mark.hardware
    def test_create_phase_from_array_default(self, open_slm):
        """测试从弧度数组创建相位图（使用默认参数）"""
        # 创建 0-2π 的相位
        phase_rad = np.linspace(0, 2 * np.pi, 100).reshape(10, 10)
        grayscale = open_slm.create_phase_from_array(phase_rad)

        assert grayscale.dtype == np.uint16
        assert grayscale.shape == (10, 10)
        assert np.all(grayscale >= 0)
        assert np.all(grayscale <= 1023)

    def test_create_phase_from_array_custom_max(self, open_slm):
        """测试从弧度数组创建相位图（自定义最大值）"""
        phase_rad = np.linspace(0, 2 * np.pi, 100).reshape(10, 10)
        grayscale = open_slm.create_phase_from_array(phase_rad, max_grayscale=512)

        assert np.all(grayscale >= 0)
        assert np.all(grayscale <= 512)

    def test_create_phase_clip_values(self, open_slm):
        """测试灰度值裁剪到有效范围"""
        # 超出 2π 的相位值
        phase_rad = np.array([[0, 4 * np.pi]])  # 2π 的 2 倍
        grayscale = open_slm.create_phase_from_array(phase_rad)
        assert np.all(grayscale <= 1023)

    def test_load_gray_from_csv(self, open_slm, tmp_path):
        """测试从 CSV 文件加载灰度数据"""
        # 创建测试 CSV 文件
        csv_content = "Y/X,0,1,2\n"
        csv_content += "0,100,200,300\n"
        csv_content += "1,400,500,600\n"

        csv_file = tmp_path / "test_phase.csv"
        csv_file.write_text(csv_content)

        phase = open_slm.load_gray_from_csv(str(csv_file))

        assert phase.dtype == np.uint16
        assert phase.shape == (2, 3)
        assert phase[0, 0] == 100
        assert phase[1, 2] == 600

    def test_load_gray_from_csv_not_found(self, open_slm):
        """测试加载不存在的 CSV 文件"""
        with pytest.raises(FileNotFoundError):
            open_slm.load_gray_from_csv("/nonexistent/path.csv")

    @pytest.mark.hardware
    def test_save_phase_to_csv_roundtrip(self, open_slm, tmp_path):
        """测试硬件会话中的弧度相位 CSV 导出与回读"""
        phase_rad = np.zeros(Santec.Panel_Res[::-1], dtype=np.float64)
        phase_rad[0, 0] = np.pi / 2
        phase_rad[-1, -1] = 2 * np.pi
        csv_file = tmp_path / "test_phase.csv"

        open_slm.save_phase_to_csv(phase_rad, csv_file)

        assert csv_file.exists()
        exported = np.loadtxt(csv_file, delimiter=",", skiprows=1)[:, 1:]
        np.testing.assert_allclose(exported, phase_rad)


class TestPatternTypes:
    """测试不同类型的相位图案生成（参考 notebooks/slm_test.py）"""

    RESOLUTION = (1920, 1200)  # SLM 分辨率

    def get_mem_num(self):
        return np.random.randint(1, 128)

    def generate_checkerboard(self, period: int = 100) -> np.ndarray:
        """生成棋盘格相位图案"""
        height, width = self.RESOLUTION[1], self.RESOLUTION[0]
        max_val = 1023

        y = np.arange(height) // period
        x = np.arange(width) // period
        X, Y = np.meshgrid(x, y)

        checker = (X + Y) % 2
        img = (checker * max_val).astype(np.uint16)
        return img

    def generate_blazed_grating(
        self, period: int = 100, direction: str = "horizontal"
    ) -> np.ndarray:
        """生成闪耀光栅相位图案"""
        height, width = self.RESOLUTION[1], self.RESOLUTION[0]
        max_val = 1023

        if direction == "horizontal":
            y = np.arange(height)
            grating = (y % period) / period * max_val
            img = np.tile(grating[:, np.newaxis], (1, width))
        else:
            x = np.arange(width)
            grating = (x % period) / period * max_val
            img = np.tile(grating[np.newaxis, :], (height, 1))

        return img.astype(np.uint16)

    def generate_binary_grating(
        self, b: int = 2, a: int = 3, direction: str = "horizontal"
    ) -> np.ndarray:
        """生成二元光栅相位图案"""
        height, width = self.RESOLUTION[1], self.RESOLUTION[0]
        max_val = 511  # 半值对应 π

        if direction == "horizontal":
            y = np.arange(height)
            grating = np.where(y % (a + b) < b, 0, max_val)
            img = np.tile(grating[:, np.newaxis], (1, width))
        else:
            x = np.arange(width)
            grating = np.where(x % (a + b) < b, 0, max_val)
            img = np.tile(grating[np.newaxis, :], (height, 1))

        return img.astype(np.uint16)

    def generate_focus(
        self, focal_length: float, wavelength: float = 1064e-9, pixel_size: float = 8e-6
    ) -> np.ndarray:
        """生成聚焦相位图案（抛物面）"""
        height, width = self.RESOLUTION[1], self.RESOLUTION[0]
        max_val = 1023

        x = np.arange(width) - width // 2
        y = np.arange(height) - height // 2
        X, Y = np.meshgrid(x, y)

        R2 = X**2 + Y**2
        phase = (np.pi / wavelength / focal_length) * (R2 * pixel_size**2)
        phase_wrapped = np.mod(phase, 2 * np.pi)
        img = (phase_wrapped / (2 * np.pi) * max_val).astype(np.uint16)

        return img

    @pytest.mark.hardware
    def test_write_checkerboard_pattern(self, open_slm):
        """测试写入棋盘格相位图"""
        phase = self.generate_checkerboard(period=50)
        open_slm.display_data(phase, memory_number=1)

    @pytest.mark.hardware
    def test_write_blazed_grating_horizontal(self, open_slm):
        """测试写入水平闪耀光栅"""
        phase = self.generate_blazed_grating(period=20, direction="horizontal")
        open_slm.display_data(phase, memory_number=2)

    @pytest.mark.hardware
    def test_write_blazed_grating_vertical(self, open_slm):
        """测试写入垂直闪耀光栅"""
        phase = self.generate_blazed_grating(period=20, direction="vertical")
        open_slm.display_data(phase, memory_number=3)

    @pytest.mark.hardware
    def test_write_binary_grating(self, open_slm):
        """测试写入二元光栅"""
        phase = self.generate_binary_grating(b=5, a=10, direction="horizontal")
        open_slm.display_data(phase, memory_number=4)

    @pytest.mark.hardware
    def test_write_focus_pattern(self, open_slm: Santec):
        """测试写入聚焦相位图"""
        phase = self.generate_focus(focal_length=0.01, wavelength=532e-9)
        phase = open_slm.create_phase_from_array(phase)
        mem_num = 20
        open_slm.display_data(phase, memory_number=mem_num)

    @pytest.mark.hardware
    def test_helper_to_circle_pattern(self, open_slm):
        from ao_shaping.utils.wavefront.pattern_helper import PatternHelper

        helper = PatternHelper(self.RESOLUTION)
        phase_rad = helper.circular_grating(
            radius=float(200),
            phase_range=float(2 * np.pi),
        )
        assert (
            phase_rad.shape[1] == self.RESOLUTION[0]
            and phase_rad.shape[0] == self.RESOLUTION[1]
        )
        phase = open_slm.create_phase_from_array(phase_rad)
        open_slm.display_data(phase, memory_number=6)

    @pytest.mark.hardware
    def test_helper_to_zernike(self, open_slm: Santec):
        from ao_shaping.utils.wavefront.pattern_helper import PatternHelper

        helper = PatternHelper(self.RESOLUTION)
        # 弧度路径 (2026-09 fix + 2026-09-15 raw-only): generate_zernike_polynomial
        # 返回未包裹弧度相位, 直接喂给 create_phase_from_array (不做 uint16 转换,
        # AGENTS.md 反模式)。
        phase_rad = helper.generate_zernike_polynomial(coefficients={(2, 0): 15.0})
        assert (
            phase_rad.shape[1] == self.RESOLUTION[0]
            and phase_rad.shape[0] == self.RESOLUTION[1]
        )
        phase = open_slm.create_phase_from_array(phase_rad)
        mem_num = self.get_mem_num()
        open_slm.display_data(phase, memory_number=mem_num)

    @pytest.mark.hardware
    def test_write_black_phase(self, open_slm: Santec):
        phase_rad = np.zeros(self.RESOLUTION[::-1])
        phase = open_slm.create_phase_from_array(phase_rad)
        assert (
            phase.shape[1] == self.RESOLUTION[0]
            and phase_rad.shape[0] == self.RESOLUTION[1]
        )
        mem_num = self.get_mem_num()
        open_slm.display_data(phase, memory_number=mem_num)

    @pytest.mark.hardware
    def test_full_pattern_workflow(self, open_slm):
        """测试完整的相位图案工作流程"""
        patterns = [
            ("checkerboard", self.generate_checkerboard(period=100), 1),
            (
                "blazed_h",
                self.generate_blazed_grating(period=20, direction="horizontal"),
                2,
            ),
            (
                "blazed_v",
                self.generate_blazed_grating(period=20, direction="vertical"),
                3,
            ),
            (
                "binary",
                self.generate_binary_grating(b=3, a=7, direction="horizontal"),
                4,
            ),
            ("focus", self.generate_focus(focal_length=1.0), 5),
        ]

        for _name, phase, mem_num in patterns:
            open_slm.display_data(phase, memory_number=mem_num)


class TestShiftCorrection:
    """测试平移校正功能"""

    def test_shift_init_params(self):
        """测试初始化时的平移参数"""
        slm = Santec(slm_number=1, shift_x=10, shift_y=-5)
        assert slm.shift_x == 10
        assert slm.shift_y == -5

    def test_shift_default_params(self):
        """测试默认平移参数为0"""
        slm = Santec(slm_number=1)
        assert slm.shift_x == 0
        assert slm.shift_y == 0

    def test_set_shift_runtime(self):
        """测试运行时设置平移参数"""
        slm = Santec(slm_number=1)
        slm.set_shift(shift_x=20, shift_y=30)
        assert slm.shift_x == 20
        assert slm.shift_y == 30

    def test_apply_shift_positive(self):
        """测试正向平移（shift_x=右，shift_y=下）"""
        slm = Santec(slm_number=1, shift_x=5, shift_y=3)
        phase = np.zeros((10, 10), dtype=np.uint16)
        phase[2:8, 2:8] = 100  # 中心6x6区域设为100

        shifted = slm._apply_shift(phase)

        # 验证：原数据向右移动5，向下移动3
        assert shifted[5, 7] == 100  # 原(2,2) → (5,7)
        assert shifted[2, 2] == 0  # 左上角应为0

    def test_apply_shift_negative(self):
        """测试负向平移（shift_x=左，shift_y=上）"""
        slm = Santec(slm_number=1, shift_x=-5, shift_y=-3)
        phase = np.zeros((10, 10), dtype=np.uint16)
        phase[2:8, 2:8] = 100  # 中心6x6区域设为100

        shifted = slm._apply_shift(phase)

        # 验证：原数据向左移动5，向上移动3
        assert shifted[2, 2] == 100  # 原(5,5) → (2,2)
        assert shifted[7, 7] == 0  # 右下角应为0

    def test_apply_shift_no_shift(self):
        """测试无平移时返回原数组"""
        slm = Santec(slm_number=1, shift_x=0, shift_y=0)
        phase = np.ones((10, 10), dtype=np.uint16) * 100

        shifted = slm._apply_shift(phase)

        assert np.array_equal(shifted, phase)

    def test_apply_shift_boundary(self):
        """测试边界情况：平移量大于数组尺寸"""
        slm = Santec(slm_number=1, shift_x=15, shift_y=15)
        phase = np.zeros((10, 10), dtype=np.uint16)
        phase[5, 5] = 100

        shifted = slm._apply_shift(phase)

        # 验证：全部移出视野，结果全为0
        assert np.all(shifted == 0)

    def test_apply_shift_partial_out_of_bounds(self):
        """测试部分超出边界的情况"""
        slm = Santec(slm_number=1, shift_x=8, shift_y=0)
        phase = np.zeros((10, 10), dtype=np.uint16)
        phase[0, 0] = 100  # (0,0) → shifted[0,8]=100
        phase[5, 5] = 200  # (5,5) → shifted[5,13] out of bounds → 0

        shifted = slm._apply_shift(phase)

        # (0,0) → (0,8) 在范围内
        assert shifted[0, 0] == 0  # vacated
        assert shifted[0, 8] == 100  # shifted position
        # (5,5) → (5,13) 完全超出边界 → cval=0
        assert shifted[5, 5] == 0  # vacated


class TestIntegration:
    """集成测试"""

    @pytest.mark.hardware
    def test_full_workflow(self):
        """测试完整的工作流程"""
        with Santec(slm_number=1) as slm:
            # 设置波长
            slm.set_wavelength(1064)

            # 生成并写入相位图案
            phase = np.zeros((1080, 1920), dtype=np.uint16)
            phase[500:580, 900:1020] = 511  # 添加一个中心图案
            slm._write_phase(phase, memory_number=1)

            # 显示相位图
            slm._display_memory(1)

    @pytest.mark.hardware
    def test_full_workflow_direct_display(self):
        """测试完整的工作流程"""
        with Santec(slm_number=1, video_mode=0) as slm:
            # 生成并写入相位图案
            phase = np.zeros((1080, 1920), dtype=np.uint16)
            phase[500:580, 900:1020] = 511  # 添加一个中心图案
            slm.display_data(phase)

    @pytest.mark.hardware
    def test_verify_display_memory(self, open_slm):
        """测试验证显示内存编号"""
        import ctypes

        # 写入相位到内存
        phase = np.zeros((1200, 1920), dtype=np.uint16)
        phase[500:600, 900:1020] = 512
        open_slm._write_phase(phase, memory_number=5)

        # 显示内存
        open_slm._display_memory(5)

        # 验证显示的内存编号
        displayed_mem = ctypes.c_ulong(0)
        ret = open_slm._slm.SLM_Ctrl_ReadDS(
            open_slm.slm_number, ctypes.byref(displayed_mem)
        )
        assert ret == 0, f"读取显示内存失败，错误码 {ret}"
        assert displayed_mem.value == 5, f"显示内存应该是5，实际是{displayed_mem.value}"


class TestCorrectionCSVLoading:
    """测试误差矫正CSV载入功能"""

    def test_default_correction_loading(self):
        """测试默认载入误差矫正数据"""
        slm = Santec(slm_number=1)
        assert slm._correction is not None

    def test_manual_correction_path_override(self, tmp_path):
        """测试手动指定correction_csv_path覆盖自动载入"""
        csv_content = "Y/X,0,1,2\n0,100,200,300\n1,400,500,600\n"
        csv_file = tmp_path / "test_correction.csv"
        csv_file.write_text(csv_content)

        slm = Santec(slm_number=1, correction_csv_path=str(csv_file))
        assert slm._correction.csv_path == csv_file

    def test_correction_none_path(self):
        """测试 correction_csv_path=None 时使用空矫正"""
        slm = Santec(slm_number=1, correction_csv_path=None)
        assert slm._correction.is_valid is False

    def test_correction_application_unaffected_by_shift(self):
        """测试误差矫正应用不受shiftx/y影响"""
        phase_rad = np.linspace(0, 2 * np.pi, 100).reshape(10, 10)

        slm_no_shift = Santec(slm_number=1, shift_x=0, shift_y=0)
        slm_with_shift = Santec(slm_number=1, shift_x=10, shift_y=-5)

        assert slm_no_shift.shift_x == 0
        assert slm_no_shift.shift_y == 0
        assert slm_with_shift.shift_x == 10
        assert slm_with_shift.shift_y == -5

        grayscale_no_shift = slm_no_shift.create_phase_from_array(phase_rad)
        grayscale_with_shift = slm_with_shift.create_phase_from_array(phase_rad)

        assert grayscale_no_shift.dtype == np.uint16
        assert grayscale_with_shift.dtype == np.uint16
        assert np.all(grayscale_no_shift >= 0)
        assert np.all(grayscale_no_shift <= 1023)
        assert np.all(grayscale_with_shift >= 0)
        assert np.all(grayscale_with_shift <= 1023)

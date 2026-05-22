# Betaflight 硬件测试说明

这个文件夹用于测试和部署：

```text
训练好的 policy 输出
-> Betaflight RC 通道
-> MSP_SET_RAW_RC
-> 飞控
```

当前已经验证过的链路是：

```text
policy obs[26]
-> action[4]
-> RC channels
-> MSP_SET_RAW_RC
-> Betaflight
-> MSP_RC readback
```

这些脚本优先用于桌面/树莓派上的 bench test。运行 USB 测试时不要解锁，不要接飞行电池，不要装桨。

## 文件说明

```text
policy_inference.py
```

加载训练好的 RSL-RL policy，并做最小推理：

```text
obs[26] -> action[4]
```

默认加载本文件夹内的模型：

```text
models/s1_waypoint_passing/cfgs.pkl
models/s1_waypoint_passing/model_800.pt
```

```text
betaflight_rc_adapter.py
```

最简单的 action 到 RC 转换测试。它只打印 RC，不连接飞控。

```text
test_action_to_msp_usb.py
```

把 fake action 转成 RC，然后通过 USB 发给 Betaflight：

```text
/dev/ttyACM0
```

这个脚本只发送，不做 readback 检查。

```text
test_action_to_msp_usb_readback.py
```

把 fake action 转成 RC，发送 `MSP_SET_RAW_RC`，然后请求 `MSP_RC` 读回。

验证的是：

```text
fake action -> RC -> MSP_SET_RAW_RC -> Betaflight -> MSP_RC readback
```

```text
test_policy_to_msp_usb_readback.py
```

加载真实 policy，用一个 fake 26 维 obs 推理一次，把得到的 action 转成 RC，发送给 Betaflight，并读回检查。

```text
test_policy_100hz_msp_usb.py
```

加载真实 policy，用动态 fake mocap state 构造 26 维 obs，以 100 Hz 连续推理、限幅、低通滤波、发送 MSP RC，并周期性 readback。每个循环都会写 CSV 日志。

```text
obs_builder.py
```

把 mocap-style state 拼成和仿真 eval 一致的 26 维 obs。

输入状态是：

```text
timestamp_s
uav_pos
uav_quat_wxyz
payload_pos
target_pos
next_target_pos
```

内部计算：

```text
rel_pos
next_rel_pos
base_lin_vel
rotation matrix
last_actions
cable_angle
cable_angle_vel
```

注意：`last_actions` 使用上一帧 policy action 的 clip 后结果，不再一直固定为 0。

```text
state_provider.py
```

定义状态来源接口。目前包含：

```text
BaseStateProvider
FakeStateProvider
StateTimeoutGuard
```

`FakeStateProvider` 产生 fake mocap state。后面接 OptiTrack/Motive 时，新增一个 provider，保持输出同样的 `MocapState` 即可。

`StateTimeoutGuard` 用于检查状态时间戳是否停住、倒退，或者两帧间隔是否过大。一旦状态异常，主循环会退出并发送 neutral low throttle。

## 通道顺序

脚本发送 `MSP_SET_RAW_RC` 时使用的顺序是：

```text
[roll, pitch, throttle, yaw, aux1, aux2, aux3, aux4]
```

Betaflight 的 `MSP_RC` 读回顺序观察到是：

```text
[roll, pitch, yaw, throttle, aux1, aux2, aux3, aux4]
```

所以 readback 测试里会把 expected 做一次重排后再比较。

## 当前安全限幅

`test_policy_100hz_msp_usb.py` 当前使用保守限幅：

```text
roll:     +/-150 us
pitch:    +/-150 us
yaw:      +/-100 us
throttle: 1000..1200 us
```

注意：当前 throttle 还不是飞行可用映射，只是 USB/bench test 的低油门安全范围。

## 依赖

在运行这些脚本的 Python 环境中安装：

```bash
python3 -m pip install pyserial torch numpy
```

还需要当前环境能导入项目里的 `rsl_rl` 包。可以在项目根目录运行，或者把项目路径加入 `PYTHONPATH`。

## USB 测试连接方式

用 USB 数据线连接电脑/树莓派和飞控。

默认串口是：

```text
/dev/ttyACM0
```

注意：同一时间只能有一个程序占用这个 USB 串口。如果 Python 正在使用 `/dev/ttyACM0`，Betaflight Configurator 就不能同时打开 Receiver 页面。

一根 USB 线可以做：

```text
Python 发 MSP_SET_RAW_RC
Python 请求 MSP_RC readback
验证数值链路
```

一根 USB 线不能同时做：

```text
Python 发 MSP
Betaflight Configurator 实时看 Receiver 页面
```

如果要同时看 Receiver 页面，需要第二条链路：

```text
电脑 USB -> 飞控 USB -> Betaflight Configurator
电脑/树莓派 -> USB-TTL -> 飞控 UART6 -> Python 发 MSP
```

USB-TTL 接线：

```text
USB-TTL TX  -> 飞控 RX6
USB-TTL RX  -> 飞控 TX6
USB-TTL GND -> 飞控 GND
不要接 5V
```

## 推荐测试顺序

1. 不连接飞控，只验证 fake action 到 RC：

```bash
python3 betaflight_rc_adapter.py
```

2. 连接飞控 USB，验证 fake action 的 MSP 发送和 readback：

```bash
python3 test_action_to_msp_usb_readback.py
```

期望看到：

```text
match: True
```

3. 验证真实 policy 单次输出到 MSP readback：

```bash
python3 test_policy_to_msp_usb_readback.py
```

期望看到：

```text
match: True
```

4. 验证真实 policy 100 Hz 连续发送：

```bash
python3 test_policy_100hz_msp_usb.py
```

默认运行 10 秒。指定运行时间：

```bash
python3 test_policy_100hz_msp_usb.py --duration_s 30
```

脚本会在本文件夹下写 CSV：

```text
logs/policy_100hz_msp_usb_YYYYMMDD_HHMMSS.csv
```

CSV 包含：

```text
time_s
state_timestamp_s
loop_dt_s
state_ok
uav_pos_x/y/z
uav_quat_w/x/y/z
payload_pos_x/y/z
target_pos_x/y/z
next_target_pos_x/y/z
obs_0..obs_25
raw_action_0..raw_action_3
clipped_action_0..clipped_action_3
filtered_action_0..filtered_action_3
sent_rc_0..sent_rc_7
readback_0..readback_7
match
error
```

状态 timeout 参数：

```bash
python3 test_policy_100hz_msp_usb.py --state_timeout_s 0.2 --max_state_dt_s 0.2
```

如果后面接真实动捕，这两个参数会用于防止旧状态继续驱动 policy。

中途按 `Ctrl+C` 停止。脚本退出前会自动发送 neutral low throttle：

```text
[1500, 1500, 1000, 1500, 1000, 1000, 1000, 1000]
```

## 目前已经验证了什么

这些测试已经验证：

```text
Python 可以加载 policy
policy 输出可以转成 RC
Betaflight 能收到 MSP_SET_RAW_RC
Betaflight 的 MSP_RC readback 和预期一致
100 Hz policy-to-MSP 循环可以运行
```

## 目前还没有验证什么

这些测试不能证明飞机已经可以飞。

飞行前还必须验证：

```text
用第二串口看 Receiver 页面
roll/pitch/yaw 方向是否正确
Betaflight rates 是否和仿真 action scale 对齐
throttle hover 点和安全限幅
Betaflight PID/filter 是否合适
真实 26 维 obs 构造
OptiTrack 或动捕接入
timeout 和 emergency stop
系留低功率测试
```

## 当前 obs builder 状态

现在已经有 fake obs builder：

```text
fake mocap state
-> obs[26]
-> policy
-> RC
-> MSP
```

当前 `obs_builder.py` 先用 fake state 模拟真实动捕输入：

```text
timestamp_s
uav_pos
uav_quat_wxyz
payload_pos
target_pos
next_target_pos
last_actions
```

然后内部计算：

```text
uav_velocity = (uav_pos - last_uav_pos) / dt
rel_pos = target_pos - uav_pos
next_rel_pos = next_target_pos - uav_pos
rotmat = quat_to_rotmat(uav_quat_wxyz)
cable_vector = payload_pos - uav_pos
cable_angle
cable_angle_vel = (cable_angle - last_cable_angle) / dt
```

下一步是把 fake state 替换成 OptiTrack/Motive 或其它动捕系统的真实状态，并保留相同的 26 维 obs 输出接口。

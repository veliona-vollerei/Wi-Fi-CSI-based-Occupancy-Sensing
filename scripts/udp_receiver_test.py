"""Inspect live CSI UDP packets. No raw writes and no inference."""
import argparse, collections, json, socket, struct, time
from pathlib import Path


def inspect(data):
    if len(data) < 4:
        raise ValueError('short_magic')
    magic = struct.unpack_from('<I', data)[0]
    if magic != 0xC5110001:
        return {'kind': 'non_csi', 'magic': hex(magic)}
    if len(data) < 20:
        raise ValueError('short_csi_header')
    _, node, antennas, pairs, frequency, sequence, rssi, noise, _, _ = struct.unpack_from('<IBBHIIbbBB', data)
    length = len(data) - 20
    if not node or not antennas or not pairs:
        raise ValueError('invalid_header_dimensions')
    if length != antennas * pairs * 2:
        raise ValueError('header_payload_length_mismatch')
    if length not in (128, 256, 384, 512, 612):
        raise ValueError('unsupported_csi_length_' + str(length))
    return dict(kind='csi', node=node, length=length, rssi=rssi, noise=noise,
                pair_count=pairs, frequency_mhz=frequency, sequence=sequence)


def run(seconds, port, expected_ip, expected_node):
    counts = collections.Counter()
    sources = collections.Counter()
    lengths = collections.Counter()
    nodes = collections.Counter()
    errors = collections.Counter()
    others = collections.Counter()
    rates = collections.Counter()
    samples = []
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        sock.bind(('0.0.0.0', port))
        print('Listening on 0.0.0.0:' + str(port), flush=True)
        start = time.perf_counter()
        while True:
            elapsed = time.perf_counter() - start
            if elapsed >= seconds:
                break
            sock.settimeout(min(0.5, seconds - elapsed))
            try:
                data, source = sock.recvfrom(65535)
            except socket.timeout:
                continue
            counts['udp_packets'] += 1
            sources[source[0]] += 1
            try:
                item = inspect(data)
            except ValueError as exc:
                errors[str(exc)] += 1
                continue
            if item['kind'] != 'csi':
                others[item['magic']] += 1
                continue
            counts['csi_packets'] += 1
            lengths[str(item['length'])] += 1
            nodes[str(item['node'])] += 1
            rates[int(time.perf_counter() - start)] += 1
            if (expected_ip in (None, '', 'auto') or source[0] == expected_ip) and item['node'] == expected_node and item['length'] == 384:
                counts['expected_node_384_packets'] += 1
            if len(samples) < 5:
                samples.append(dict(item, source_ip=source[0], source_port=source[1]))
        duration = time.perf_counter() - start
    return dict(status='PASS' if counts['expected_node_384_packets'] > 0 and not errors and duration >= 30 else 'FAIL',
                duration_seconds=duration, bind='0.0.0.0:' + str(port),
                expected_source_ip=expected_ip, expected_node=expected_node,
                counts=dict(counts), source_ips=dict(sources), node_ids=dict(nodes),
                csi_payload_lengths=dict(lengths), malformed_packets=sum(errors.values()),
                malformed_reasons=dict(errors), non_csi_magic_counts=dict(others),
                udp_packets_per_second=counts['udp_packets']/duration,
                csi_packets_per_second=counts['csi_packets']/duration,
                expected_node_384_per_second=counts['expected_node_384_packets']/duration,
                csi_packets_by_second=[rates[i] for i in range(int(seconds))], samples=samples)


if __name__ == '__main__':
    from network_utils import load_network_config
    _cfg = load_network_config()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=35)
    parser.add_argument('--port', type=int, default=_cfg['udp_port'])
    parser.add_argument('--expected-ip', default=_cfg['esp32_ip'])
    parser.add_argument('--expected-node', type=int, default=_cfg['node_id'])
    parser.add_argument('--report', type=Path)
    args=parser.parse_args()
    if args.seconds < 30: parser.error('Measurement must last at least 30 seconds')
    result=run(args.seconds,args.port,args.expected_ip,args.expected_node)
    text=json.dumps(result,indent=2)
    print(text)
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        with args.report.open('x',encoding='utf-8') as f: f.write(text+'\n')
    raise SystemExit(0 if result['status']=='PASS' else 1)

"""Build index.html: trace every notebook solution line by line and embed the frames.

Run: python3 visualizer/build_visualizer.py  (reads the notebook next to this folder)
"""
import ast
import io
import json
import re
import sys
import tokenize
import types
from collections import Counter, defaultdict, deque
from pathlib import Path

# ── Paths and limits ─────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent
NOTEBOOK_PATH = ROOT.parent / 'DSA_Interview_Prep.ipynb'
TEMPLATE_PATH = ROOT / 'template.html'
OUTPUT_PATH = ROOT / 'index.html'

MAX_FRAMES = 1500
SOLUTION_FILE = '<solution>'
SKIP_CODE_NAMES = {'<lambda>', '<genexpr>', '<listcomp>', '<dictcomp>', '<setcomp>'}
SAFE_CALLS = {'len', 'max', 'min', 'abs', 'ord', 'chr', 'sum', 'sorted', 'set', 'tuple', 'list',
              'int', 'float', 'str', 'any', 'all', 'range', 'bool', 'divmod', 'isinstance'}
SAFE_METHODS = {'get', 'index', 'copy', 'values', 'keys', 'items', 'count'}


# ── Example drivers (not traced: they live in this file, not in <solution>) ──

def run_ops(cls_name, init_args, ops, ns):
    """Construct a design-problem class and call its methods in order."""
    obj = ns[cls_name](*init_args)
    results = [None]
    for name, *args in ops:
        results.append(getattr(obj, name)(*args))
    return results


def codec_round_trip(root, ns):
    """Serialize, then deserialize, with the notebook's Codec (8.7)."""
    codec = ns['Codec']()
    return codec.deserialize(codec.serialize(root))


# ── View helpers (called from 'derived' expressions; read-only, never traced) ──

def cache_order(head, tail, limit=64):
    """(key, val) pairs of an LRU list from most to least recent (7.5)."""
    order, node = [], head.next
    while node is not tail and len(order) < limit:
        order.append((node.key, node.val))
        node = node.next
    return order


def cache_values(cache):
    """key -> stored value, hiding the node objects (7.5)."""
    return {key: node.val for key, node in cache.items()}


def land_grid(m, n, parent):
    """'1' for cells already added to the union-find, else '0' (11.9)."""
    return [['1' if (r, c) in parent else '0' for c in range(n)] for r in range(m)]


def all_intervals(schedule):
    """Every busy interval of every employee, sorted (13.5)."""
    return sorted(interval for intervals in schedule for interval in intervals)


def roots_of(parent):
    """Component root of each index, without the path compression find() performs (15.2)."""
    roots = []
    for i in range(len(parent)):
        while parent[i] != i:
            i = parent[i]
        roots.append(i)
    return roots


VIEW_HELPERS = {
    'run_ops': run_ops, 'codec_round_trip': codec_round_trip, 'cache_order': cache_order,
    'cache_values': cache_values, 'land_grid': land_grid, 'all_intervals': all_intervals,
    'roots_of': roots_of,
}


# ── Per-problem specs ────────────────────────────────────────────────────────
# ex: (kind, call expression, expected expression or None)
# viz: panel specs consumed by template.html
# derived: extra values computed from the live frame (Python expressions)
# out: how to display the result ('fn' applies ns[fn]; 'arg0' shows the mutated first argument)
# norm: how to compare the result with the expectation

def pairs_graph(edges, flip=False, directed=True, n=None, start=0):
    nodes = list(range(start, start + n)) if n is not None else sorted(
        {u for e in edges for u in e[:2]})
    out = [[e[1], e[0]] + list(e[2:]) if flip else list(e) for e in edges]
    return {'nodes': nodes, 'edges': out, 'directed': directed}


def schedule_graph(s1, s2):
    nodes = list(dict.fromkeys(s1 + s2))
    edges = []
    for schedule in (s1, s2):
        for a, b in zip(schedule, schedule[1:]):
            if [a, b] not in edges:
                edges.append([a, b])
    return {'nodes': nodes, 'edges': edges, 'directed': True}


def alien_graph(words):
    """Letters plus the first-difference edge of each adjacent word pair (11.8)."""
    nodes = list(dict.fromkeys(ch for word in words for ch in word))
    edges = []
    for first, second in zip(words, words[1:]):
        for u, v in zip(first, second):
            if u != v:
                if [u, v] not in edges:
                    edges.append([u, v])
                break
    return {'nodes': nodes, 'edges': edges, 'directed': True}


SPECS = {
    '1.1': dict(
        ex=[('Normal', "group_anagrams(['eat','tea','tan','ate','nat','bat'])",
             "[['eat','tea','ate'],['tan','nat'],['bat']]"),
            ('Edge: empty words', "group_anagrams(['',''])", "[['','']]"),
            ('Complex: multiplicity', "group_anagrams(['ab','aab','ba'])", "[['ab','ba'],['aab']]")],
        norm='groups',
        viz=[{'t': 'array', 'v': 'words', 'focus': [['word', 'orange']], 'title': 'words'},
             {'t': 'array', 'v': 'counts', 'alpha': 'a', 'focus_idx': [['letter_idx', 'orange']],
              'title': 'counts (26 letters)', 'hide_zero': True},
             {'t': 'map', 'v': 'groups', 'title': 'groups: signature → words'}],
        derived={'letter_idx': "ord(letter) - ord('a')"}),
    '1.2': dict(
        ex=[('Normal', 'top_k_frequent([4,4,4,2,2,9], 2)', '[4,2]'),
            ('Edge: single value', 'top_k_frequent([7], 1)', '[7]'),
            ('Complex: ties & negatives', 'top_k_frequent([-1,-1,0,0,5,3,3,3], 2)', '[3,-1]')],
        norm='set',
        viz=[{'t': 'array', 'v': 'nums', 'focus': [['value', 'orange']]},
             {'t': 'map', 'v': 'counts', 'focus': [['value', 'orange']]},
             {'t': 'array', 'v': 'buckets', 'ptr': [['count', 'blue']], 'title': 'buckets[frequency]'},
             {'t': 'seq', 'v': 'res', 'mode': 'list'}]),
    '1.3': dict(
        ex=[('Normal', 'product_except_self([2,3,4,5])', '[60,40,30,24]'),
            ('Edge: two zeros', 'product_except_self([0,5,0])', '[0,0,0]'),
            ('Complex: zero & negative', 'product_except_self([-1,0,2,3])', '[0,-6,0,0]')],
        viz=[{'t': 'array', 'v': 'nums', 'ptr': [['i', 'orange']]},
             {'t': 'array', 'v': 'res', 'ptr': [['i', 'orange']]},
             {'t': 'values', 'vs': ['prefix', 'suffix']}]),
    '1.4': dict(
        ex=[('Normal', 'longest_consecutive([9,2,1,4,3,2])', '4'),
            ('Edge: empty', 'longest_consecutive([])', '0'),
            ('Complex: two runs', 'longest_consecutive([-2,-1,0,2,5,6,7,8])', '4')],
        viz=[{'t': 'array', 'v': 'nums'},
             {'t': 'map', 'v': 'values', 'focus': [['value', 'orange'], ['end', 'blue']],
              'range': ['start', 'end'], 'title': 'values (set)'},
             {'t': 'values', 'vs': ['start', 'end', 'res']}]),
    '1.5': dict(
        ex=[('Normal: valid', "valid_sudoku(SUDOKU_VALID)", 'True'),
            ('Edge: empty board', "valid_sudoku([['.'] * 9 for _ in range(9)])", 'True'),
            ('Complex: box conflict', "valid_sudoku(SUDOKU_BOX_CONFLICT)", 'False')],
        viz=[{'t': 'grid', 'v': 'board', 'cells': [['row_cell', 'orange'], ['col_cell', 'blue'],
                                                  ['box_cell', 'purple']], 'boxes': 3,
              'region': ['box_top', 'box_bottom', 'box_left', 'box_right'],
              'region_note': 'blue tint = box i', 'stack': True},
             {'t': 'boxindex', 'v': 'board', 'i': 'i', 'j': 'j', 'n': 3,
              'title': 'box_cell = [3*(i//3) + j//3, 3*(i%3) + j%3]'},
             {'t': 'map', 'v': 'row', 'title': 'row i digits'},
             {'t': 'map', 'v': 'col', 'title': 'column i digits'},
             {'t': 'map', 'v': 'box', 'title': 'box i digits'}],
        derived={'row_cell': '[i, j]', 'col_cell': '[j, i]',
                 'box_cell': '[3 * (i // 3) + j // 3, 3 * (i % 3) + j % 3]',
                 'box_top': '3 * (i // 3)', 'box_bottom': '3 * (i // 3) + 2',
                 'box_left': '3 * (i % 3)', 'box_right': '3 * (i % 3) + 2'}),
    '1.6': dict(
        ex=[('Normal', 'subarray_sum([1,2,1], 3)', '2'),
            ('Edge: zeros', 'subarray_sum([0,0], 0)', '3'),
            ('Complex: negatives', 'subarray_sum([1,-1,1,-1,1], 0)', '6')],
        viz=[{'t': 'array', 'v': 'nums', 'iter': 'for value in nums'},
             {'t': 'map', 'v': 'counts', 'focus': [['needed_prefix', 'orange'], ['prefix', 'blue']],
              'title': 'counts: prefix sum → count'},
             {'t': 'values', 'vs': ['prefix', 'needed_prefix', 'res']}]),
    '2.1': dict(
        ex=[('Normal', 'two_sum_sorted([1,3,4,8], 7)', '[2,3]'),
            ('Edge: duplicates', 'two_sum_sorted([2,2], 4)', '[1,2]'),
            ('Complex', 'two_sum_sorted([-3,-1,0,2,5,9], 4)', '[2,5]')],
        viz=[{'t': 'array', 'v': 'nums', 'ptr': [['left', 'blue'], ['right', 'purple']],
              'win': ['left', 'right'], 'shade': True},
             {'t': 'values', 'vs': ['total', 'target']}]),
    '2.2': dict(
        ex=[('Normal', 'three_sum([-2,0,1,1,2])', '[[-2,0,2],[-2,1,1]]'),
            ('Edge: all zeros', 'three_sum([0,0,0,0])', '[[0,0,0]]'),
            ('Complex: duplicates', 'three_sum([-1,0,1,2,-1,-4])', '[[-1,-1,2],[-1,0,1]]')],
        viz=[{'t': 'array', 'v': 'values', 'ptr': [['i', 'orange'], ['left', 'blue'], ['right', 'purple']],
              'win': ['left', 'right']},
             {'t': 'values', 'vs': ['total']},
             {'t': 'seq', 'v': 'res', 'mode': 'list'}]),
    '2.3': dict(
        ex=[('Normal', 'max_area([1,8,6,2,5,4,8,3,7])', '49'),
            ('Edge: two lines', 'max_area([1,1])', '1'),
            ('Complex: peak in middle', 'max_area([2,3,4,5,2])', '8')],
        viz=[{'t': 'array', 'v': 'height', 'bars': True, 'ptr': [['left', 'blue'], ['right', 'purple']],
              'win': ['left', 'right'], 'shade': True},
             {'t': 'values', 'vs': ['area', 'res']}]),
    '3.1': dict(
        ex=[('Normal', "longest_unique_substring('abcabcbb')", '3'),
            ('Edge: empty', "longest_unique_substring('')", '0'),
            ('Complex: repeat inside', "longest_unique_substring('pwwkew')", '3')],
        viz=[{'t': 'array', 'v': 's', 'ptr': [['left', 'blue'], ['right', 'orange']],
              'win': ['left', 'right'], 'chars': True},
             {'t': 'map', 'v': 'char_set', 'title': 'char_set (window)'},
             {'t': 'values', 'vs': ['res']}]),
    '3.2': dict(
        ex=[('Normal', "character_replacement('AABABBA', 1)", '4'),
            ('Edge: no edits', "character_replacement('ABCD', 0)", '1'),
            ('Complex', "character_replacement('ABAB', 2)", '4')],
        viz=[{'t': 'array', 'v': 's', 'ptr': [['left', 'blue'], ['right', 'orange']],
              'win': ['left', 'right'], 'chars': True},
             {'t': 'map', 'v': 'counts', 'title': 'counts (window counts)'},
             {'t': 'values', 'vs': ['window_len', 'max_count', 'res']}],
        derived={'window_len': 'right - left + 1', 'max_count': 'max(counts.values())'}),
    '3.3': dict(
        ex=[('Normal', "contains_permutation('ab', 'eidbaooo')", 'True'),
            ('Edge: s1 longer', "contains_permutation('abc', 'ab')", 'False'),
            ('Complex: repeated letter', "contains_permutation('aab', 'xxbaa')", 'True')],
        viz=[{'t': 'array', 'v': 's2', 'ptr': [['right', 'orange']], 'win': ['win_left', 'right'],
              'chars': True},
             {'t': 'array', 'v': 'target_counts', 'alpha': 'a', 'hide_zero': True, 'title': 'target_counts (s1)'},
             {'t': 'array', 'v': 'window_counts', 'alpha': 'a', 'hide_zero': True, 'title': 'window_counts (current window)'}],
        derived={'win_left': 'max(0, right - width + 1)'}),
    '4.1': dict(
        ex=[('Normal', "run_ops('MinStack', [], [('push',3),('push',1),('push',2),('getMin',),('top',),"
                       "('pop',),('pop',),('getMin',)], NS)", '[None,None,None,None,1,2,None,None,3]'),
            ('Edge: one value', "run_ops('MinStack', [], [('push',-5),('getMin',),('top',)], NS)",
             '[None,None,-5,-5]'),
            ('Complex: repeated minimum', "run_ops('MinStack', [], [('push',2),('push',1),('push',1),"
                                          "('pop',),('getMin',),('pop',),('getMin',)], NS)",
             '[None,None,None,None,None,1,None,2]')],
        viz=[{'t': 'seq', 'v': 'self.stack', 'mode': 'stack', 'title': 'stack of (value, current_min)'},
             {'t': 'calltree', 'title': 'operations'}]),
    '4.2': dict(
        ex=[('Normal', "eval_rpn(['2','1','+','3','*'])", '9'),
            ('Edge: single number', "eval_rpn(['42'])", '42'),
            ('Complex: truncation', "eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+'])",
             '22')],
        viz=[{'t': 'array', 'v': 'tokens', 'iter': 'for token in tokens', 'chars': True},
             {'t': 'seq', 'v': 'stack', 'mode': 'stack'},
             {'t': 'values', 'vs': ['left', 'right', 'value']}]),
    '4.3': dict(
        ex=[('Normal', 'daily_temperatures([73,74,75,71,69,72,76,73])', '[1,1,4,2,1,1,0,0]'),
            ('Edge: one day', 'daily_temperatures([30])', '[0]'),
            ('Complex: equal temps', 'daily_temperatures([70,70,72,69,71])', '[2,1,0,1,0]')],
        viz=[{'t': 'array', 'v': 'temperatures', 'ptr': [['day', 'orange'], ['previous', 'green']],
              'pend': 'stack', 'bars': True},
             {'t': 'seq', 'v': 'stack', 'mode': 'stack', 'title': 'stack (day indices)'},
             {'t': 'array', 'v': 'res', 'ptr': [['previous', 'green']]}]),
    '4.4': dict(
        ex=[('Normal', 'car_fleet(12, [10,8,0,5,3], [2,4,1,1,3])', '3'),
            ('Edge: one car', 'car_fleet(10, [0], [1])', '1'),
            ('Complex: catch up', 'car_fleet(10, [6,2], [2,4])', '1')],
        viz=[{'t': 'array', 'v': 'cars', 'iter': 'for pos, spd in cars', 'title': 'cars (position, speed)'},
             {'t': 'values', 'vs': ['time', 'last_time', 'res']}]),
    '5.1': dict(
        ex=[('Normal', "run_ops('CircularQueue', [3], [('enQueue',1),('enQueue',2),('enQueue',3),"
                       "('enQueue',4),('Rear',),('isFull',),('deQueue',),('enQueue',4),('Rear',)], NS)",
             '[None,True,True,True,False,3,True,True,True,4]'),
            ('Edge: capacity 1', "run_ops('CircularQueue', [1], [('deQueue',),('enQueue',5),('enQueue',6),"
                                 "('Front',),('deQueue',),('isEmpty',)], NS)",
             '[None,False,True,False,5,True,True]'),
            ('Complex: wrap-around', "run_ops('CircularQueue', [2], [('enQueue',4),('enQueue',7),"
                                     "('deQueue',),('enQueue',9),('Front',),('Rear',)], NS)",
             '[None,True,True,True,True,7,9]')],
        viz=[{'t': 'array', 'v': 'self.data', 'ptr': [['self.head', 'blue'], ['rear', 'purple']],
              'title': 'ring buffer self.data'},
             {'t': 'values', 'vs': ['self.head', 'self.size', 'self.capacity']},
             {'t': 'calltree', 'title': 'operations'}],
        derived={'rear': '(self.head + self.size - 1) % self.capacity if self.size else None'}),
    '5.2': dict(
        ex=[('Normal', "senate('RDD')", "'Dire'"),
            ('Edge: one senator', "senate('D')", "'Dire'"),
            ('Complex', "senate('DRRDRD')", None)],
        viz=[{'t': 'array', 'v': 'senate', 'chars': True, 'ptr': [['r_idx', 'orange'], ['d_idx', 'blue']]},
             {'t': 'seq', 'v': 'radiant', 'mode': 'queue'},
             {'t': 'seq', 'v': 'dire', 'mode': 'queue'}],
        derived={'r_idx': 'r % cycle', 'd_idx': 'd % cycle'}),
    '6.1': dict(
        ex=[('Normal', 'search_rotated([4,5,6,7,0,1,2], 0)', '4'),
            ('Edge: absent', 'search_rotated([1], 2)', '-1'),
            ('Complex: left half', 'search_rotated([6,7,0,1,2,4,5], 7)', '1')],
        viz=[{'t': 'array', 'v': 'nums', 'ptr': [['left', 'blue'], ['mid', 'orange'], ['right', 'purple']],
              'win': ['left', 'right'], 'shade': True},
             {'t': 'values', 'vs': ['target']}]),
    '6.2': dict(
        ex=[('Normal', 'find_min([3,4,5,1,2])', '1'),
            ('Edge: one value', 'find_min([7])', '7'),
            ('Complex', 'find_min([4,5,6,7,0,1,2])', '0')],
        viz=[{'t': 'array', 'v': 'nums', 'ptr': [['left', 'blue'], ['mid', 'orange'], ['right', 'purple']],
              'win': ['left', 'right'], 'shade': True}]),
    '6.3': dict(
        ex=[('Normal', 'min_speed([3,6,7,11], 8)', '4'),
            ('Edge: one pile', 'min_speed([8], 4)', '2'),
            ('Complex: h = piles', 'min_speed([30,11,23,4,20], 5)', '30')],
        viz=[{'t': 'array', 'v': 'speeds', 'by_value': True, 'title': 'candidate speeds',
              'ptr': [['left', 'blue'], ['mid', 'orange'], ['right', 'purple']],
              'win': ['left', 'right'], 'shade': True},
             {'t': 'array', 'v': 'piles', 'iter': 'for pile in piles'},
             {'t': 'values', 'vs': ['hours', 'h', 'res']}],
        derived={'speeds': 'list(range(1, max(piles) + 1))'}),
    '6.4': dict(
        ex=[('Normal', "run_ops('TimeMap', [], [('set','a','v1',2),('set','a','v2',5),('get','a',4),"
                       "('get','a',5),('get','a',1)], NS)", "[None,None,None,'v1','v2','']"),
            ('Edge: missing key', "run_ops('TimeMap', [], [('get','missing',3)], NS)", "[None,'']"),
            ('Complex: two keys', "run_ops('TimeMap', [], [('set','a','x',1),('set','b','y',2),"
                                  "('set','a','z',4),('get','a',3),('get','a',9),('get','b',1)], NS)",
             "[None,None,None,None,'x','z','']")],
        viz=[{'t': 'map', 'v': 'self.store', 'title': 'self.store'},
             {'t': 'array', 'v': 'values', 'ptr': [['left', 'blue'], ['mid', 'orange'], ['right', 'purple']],
              'win': ['left', 'right'], 'title': 'values (history of key)'},
             {'t': 'calltree', 'title': 'operations'}]),
    '7.1': dict(
        ex=[('Normal', 'remove_nth(linked([1,2,3,4]), 2)', '[1,2,4]'),
            ('Edge: single node', 'remove_nth(linked([9]), 1)', '[]'),
            ('Complex: remove head', 'remove_nth(linked([1,2,3,4,5]), 5)', '[2,3,4,5]')],
        out='linked_values',
        viz=[{'t': 'linked'}]),
    '7.2': dict(
        ex=[('Normal', 'reorder_list(linked([1,2,3,4]))', '[1,4,2,3]'),
            ('Edge: single node', 'reorder_list(linked([1]))', '[1]'),
            ('Complex: odd length', 'reorder_list(linked([1,2,3,4,5]))', '[1,5,2,4,3]')],
        out='arg0:linked_values',
        viz=[{'t': 'linked'}]),
    '7.3': dict(
        ex=[('Normal', 'copy_random_list(random_list([(7,None),(13,0),(11,2)]))',
             '[(7,None),(13,0),(11,2)]'),
            ('Edge: empty list', 'copy_random_list(random_list([]))', '[]'),
            ('Complex: equal values', 'copy_random_list(random_list([(1,1),(1,0)]))', '[(1,1),(1,0)]')],
        out='random_signature',
        viz=[{'t': 'linked'}, {'t': 'map', 'v': 'old_to_new', 'title': 'old_to_new'}]),
    '8.1': dict(
        ex=[('Normal', 'level_order(tree([3,9,20,None,None,15,7]))', '[[3],[9,20],[15,7]]'),
            ('Edge: empty tree', 'level_order(tree([]))', '[]'),
            ('Complex: uneven', 'level_order(tree([1,2,3,4,5,None,6,7]))', '[[1],[2,3],[4,5,6],[7]]')],
        viz=[{'t': 'tree', 'hl': [['node', 'orange']], 'pend': 'queue', 'done': 'res'},
             {'t': 'seq', 'v': 'queue', 'mode': 'queue'},
             {'t': 'seq', 'v': 'level', 'mode': 'list'},
             {'t': 'seq', 'v': 'res', 'mode': 'list'}]),
    '8.2': dict(
        ex=[('Normal: valid', 'is_valid_bst(tree([8,4,10,2,6,None,12]))', 'True'),
            ('Edge: empty tree', 'is_valid_bst(tree([]))', 'True'),
            ('Complex: deep violation', 'is_valid_bst(tree([5,1,7,None,None,4,8]))', 'False')],
        viz=[{'t': 'tree', 'hl': [['node', 'orange']], 'pend': 'stack'},
             {'t': 'seq', 'v': 'stack', 'mode': 'stack', 'title': 'stack of (node, lower, upper)'},
             {'t': 'values', 'vs': ['lower', 'upper']}]),
    '8.3': dict(
        ex=[('Normal', 'kth_smallest(tree([3,1,4,None,2]), 2)', '2'),
            ('Edge: one node', 'kth_smallest(tree([7]), 1)', '7'),
            ('Complex', 'kth_smallest(tree([5,3,6,2,4,None,None,1]), 3)', '3')],
        viz=[{'t': 'tree', 'hl': [['node', 'orange']], 'pend': 'stack'},
             {'t': 'seq', 'v': 'stack', 'mode': 'stack'},
             {'t': 'values', 'vs': ['k']}]),
    '8.4': dict(
        ex=[('Normal', 'build_tree([3,9,20,15,7], [9,3,15,20,7])', '[3,9,20,None,None,15,7]'),
            ('Edge: one node', 'build_tree([1], [1])', '[1]'),
            ('Complex', 'build_tree([1,2,4,5,3,6], [4,2,5,1,6,3])', '[1,2,3,4,5,6]')],
        out='tree_values',
        viz=[{'t': 'tree', 'hl': [['root', 'orange']]},
             {'t': 'array', 'v': 'preorder', 'ptr': [['pre_idx', 'orange']]},
             {'t': 'array', 'v': 'inorder', 'ptr': [['left', 'blue'], ['mid', 'orange'], ['right', 'purple']],
              'win': ['left', 'right'], 'shade': True},
             {'t': 'calltree'}]),
    '8.5': dict(
        ex=[('Normal', 'build_tree_postorder([9,3,15,20,7], [9,15,7,20,3])', '[3,9,20,None,None,15,7]'),
            ('Edge: one node', 'build_tree_postorder([1], [1])', '[1]'),
            ('Complex', 'build_tree_postorder([4,2,5,1,6,3], [4,5,2,6,3,1])', '[1,2,3,4,5,6]')],
        out='tree_values',
        viz=[{'t': 'tree', 'hl': [['root', 'orange']]},
             {'t': 'array', 'v': 'postorder', 'ptr': [['post_idx', 'orange']]},
             {'t': 'array', 'v': 'inorder', 'ptr': [['left', 'blue'], ['mid', 'orange'], ['right', 'purple']],
              'win': ['left', 'right'], 'shade': True},
             {'t': 'calltree'}]),
    '9.1': dict(
        ex=[('Normal', 'k_closest([[1,3],[-2,2]], 1)', '[[-2,2]]'),
            ('Edge: one point', 'k_closest([[2,2]], 1)', '[[2,2]]'),
            ('Complex', 'k_closest([[3,3],[5,-1],[-2,4]], 2)', '[[3,3],[-2,4]]')],
        norm='sorted',
        viz=[{'t': 'points', 'v': 'points', 'done': 'res', 'cur': ['x', 'y']},
             {'t': 'heap', 'v': 'min_heap', 'title': 'min_heap of (dist, x, y)'},
             {'t': 'seq', 'v': 'res', 'mode': 'list'}]),
    '9.2': dict(
        ex=[('Normal', 'kth_largest([3,2,1,5,6,4], 2)', '5'),
            ('Edge: one value', 'kth_largest([7], 1)', '7'),
            ('Complex: duplicates', 'kth_largest([3,2,3,1,2,4,5,5,6], 4)', '4')],
        viz=[{'t': 'array', 'v': 'nums', 'iter': 'for value in nums'},
             {'t': 'heap', 'v': 'min_heap', 'title': 'min-min_heap of the k largest'}]),
    '9.3': dict(
        ex=[('Normal', "least_interval(list('AAABBB'), 2)", '8'),
            ('Edge: no cooldown', "least_interval(list('AAABBB'), 0)", '6'),
            ('Complex: unequal counts', "least_interval(list('AAABBC'), 2)", '7')],
        viz=[{'t': 'heap', 'v': 'max_heap', 'title': 'max_heap of (-count, task)'},
             {'t': 'seq', 'v': 'queue', 'mode': 'queue', 'title': 'cooldown queue (count, ready_time, task)'},
             {'t': 'values', 'vs': ['time']}]),
    '10.1': dict(
        ex=[('Normal', 'subsets([1,2])', '[[1,2],[1],[2],[]]'),
            ('Edge: one value', 'subsets([0])', '[[0],[]]'),
            ('Complex', 'subsets([1,2,3])', None)],
        viz=[{'t': 'calltree', 'title': 'decision tree (include / exclude)'},
             {'t': 'array', 'v': 'nums', 'ptr': [['i', 'orange']]},
             {'t': 'seq', 'v': 'subset', 'mode': 'stack'},
             {'t': 'seq', 'v': 'res', 'mode': 'list'}]),
    '10.2': dict(
        ex=[('Normal', 'combination_sum([2,3,6,7], 7)', '[[2,2,3],[7]]'),
            ('Edge: impossible', 'combination_sum([2], 1)', '[]'),
            ('Complex: several answers', 'combination_sum([2,3,5], 8)', None)],
        viz=[{'t': 'calltree', 'title': 'decision tree (use again / skip)'},
             {'t': 'array', 'v': 'candidates', 'ptr': [['left', 'orange']]},
             {'t': 'seq', 'v': 'subset', 'mode': 'stack'},
             {'t': 'seq', 'v': 'res', 'mode': 'list'}]),
    '10.3-backtracking': dict(
        ex=[('Normal', 'permutations_backtracking([1,2])', '[[1,2],[2,1]]'),
            ('Edge: one value', 'permutations_backtracking([5])', '[[5]]'),
            ('Complex: three values', 'permutations_backtracking([1,2,3])', None)],
        viz=[{'t': 'calltree', 'title': 'decision tree (choose an unused index)'},
             {'t': 'array', 'v': 'nums', 'ptr': [['i', 'orange']]},
             {'t': 'seq', 'v': 'subset', 'mode': 'stack'},
             {'t': 'map', 'v': 'used_indices', 'title': 'used_indices (selected input positions)'},
             {'t': 'seq', 'v': 'res', 'mode': 'list'}]),
    '10.3': dict(
        ex=[('Normal', 'permutations([1,2])', '[[1,2],[2,1]]'),
            ('Edge: one value', 'permutations([5])', '[[5]]'),
            ('Complex', 'permutations([1,2,3])', None)],
        viz=[{'t': 'calltree', 'title': 'recursion: permute(nums[1:])'},
             {'t': 'seq', 'v': 'prev_permutations', 'mode': 'list'},
             {'t': 'array', 'v': 'p_copy', 'ptr': [['i', 'orange']]},
             {'t': 'seq', 'v': 'res', 'mode': 'list'}]),
    '10.4': dict(
        ex=[('Normal', "palindrome_partitions('aab')", "[['a','a','b'],['aa','b']]"),
            ('Edge: one char', "palindrome_partitions('a')", "[['a']]"),
            ('Complex: all same', "palindrome_partitions('aaa')", None)],
        viz=[{'t': 'calltree', 'exclude': ['palindrome'], 'title': 'decision tree (cut / extend)'},
             {'t': 'array', 'v': 's', 'chars': True, 'ptr': [['start', 'blue'], ['i', 'orange']],
              'win': ['start', 'i']},
             {'t': 'seq', 'v': 'subset', 'mode': 'stack'},
             {'t': 'seq', 'v': 'res', 'mode': 'list'}]),
    '11.1': dict(
        ex=[('Normal', "num_islands([list('110'),list('010'),list('001')])", '2'),
            ('Edge: no land', "num_islands([list('000')])", '0'),
            ('Complex: three islands', "num_islands([list('11000'),list('11000'),list('00100'),"
                                       "list('00011')])", '3')],
        viz=[{'t': 'grid', 'v': 'grid', 'cells': [['scan_cell', 'blue'], ['dfs_cell', 'orange']],
              'colors': {'1': 'land', '0': 'water'}},
             {'t': 'seq', 'v': 'stack', 'mode': 'stack'},
             {'t': 'values', 'vs': ['res']}],
        derived={'scan_cell': "[_outer['r'], _outer['c']]", 'dfs_cell': '[r, c]'}),
    '11.1-union': dict(
        ex=[('Normal', "num_islands_union([list('110'),list('010'),list('001')])", '2'),
            ('Edge: no land', "num_islands_union([list('000')])", '0'),
            ('Complex: already connected', "num_islands_union([list('110'),list('110'),list('001')])", '2')],
        viz=[{'t': 'grid', 'v': 'grid', 'cells': [['scan_cell', 'orange'], ['neighbor_cell', 'blue']],
              'colors': {'1': 'land', '0': 'water'}, 'title': 'land adjacency (orange = cell; blue = neighbor)'},
             {'t': 'grid', 'v': 'parent', 'cell_width': 76,
              'cells': [['root_a', 'orange'], ['root_b', 'blue'], ['find_cell', 'purple']],
              'title': 'parent[row][column] = (parent row, parent column); water slots unused'},
             {'t': 'grid', 'v': 'size', 'cells': [['root_a', 'orange'], ['root_b', 'blue']],
              'title': 'size (valid at land component roots)'},
             {'t': 'values', 'vs': ['res', 'a', 'b', 'root_a', 'root_b'],
              'title': 'res = initial land cells minus successful unions'}],
        derived={'scan_cell': '[r, c]', 'neighbor_cell': '[nr, nc]',
                 'root_a': '[ra, ca]', 'root_b': '[rb, cb]',
                 'find_cell': '[r, c] if pr is not None else None'}),
    '11.2': dict(
        ex=[('Normal: 4-cycle', 'clone_graph(graph([[2,4],[1,3],[2,4],[1,3]]))',
             '{1:[2,4],2:[1,3],3:[2,4],4:[1,3]}'),
            ('Edge: single node', 'clone_graph(graph([[]]))', '{1:[]}'),
            ('Complex: two nodes', 'clone_graph(graph([[2],[1]]))', '{1:[2],2:[1]}')],
        out='graph_signature',
        viz=[{'t': 'objgraph', 'hl': [['node', 'orange'], ['neighbor', 'blue'], ['copy', 'green']]},
             {'t': 'map', 'v': 'old_to_new', 'title': 'old_to_new'},
             {'t': 'calltree'}]),
    '11.3': dict(
        ex=[('Normal: diamond', 'can_finish(4, [[1,0],[2,0],[3,1],[3,2]])', 'True'),
            ('Edge: self-loop', 'can_finish(1, [[0,0]])', 'False'),
            ('Complex: cycle', 'can_finish(4, [[1,0],[2,1],[3,2],[1,3]])', 'False')],
        graph=lambda args: pairs_graph(args[1], n=args[0]),
        viz=[{'t': 'graph', 'cur': ['course', 'pre'], 'act': ['visit_set'], 'done': ['finished'],
              'ecur': [['course', 'pre']], 'title': 'graph: course → prerequisites'},
             {'t': 'map', 'v': 'graph', 'title': 'graph: course → prerequisites'},
             {'t': 'map', 'v': 'visit_set', 'title': 'visit_set (current DFS path)'},
             {'t': 'calltree'}],
        derived={'finished': '[c for c in graph if graph[c] == []]'}),
    '11.4': dict(
        ex=[('Normal', 'redundant_connection([[1,2],[1,3],[2,3]])', '[2,3]'),
            ('Edge: cycle closes late', 'redundant_connection([[1,3],[2,3],[1,2]])', '[1,2]'),
            ('Complex', 'redundant_connection([[1,2],[2,3],[3,4],[1,4],[1,5]])', '[1,4]')],
        graph=lambda args: pairs_graph(args[0], directed=False),
        viz=[{'t': 'graph', 'cur': ['u', 'v'], 'ecur': [['u', 'v']],
              'edone': {'iter': 'for u, v in edges'}, 'title': 'edges (green = already unioned)'},
             {'t': 'array', 'v': 'parent', 'ptr': [['root_u', 'orange'], ['root_v', 'blue']]},
             {'t': 'array', 'v': 'size', 'title': 'size (component size)'}]),
    '11.4-dfs': dict(
        ex=[('Normal', 'redundant_connection_dfs([[1,2],[1,3],[2,3]])', '[2,3]'),
            ('Edge: cycle closes late', 'redundant_connection_dfs([[1,3],[2,3],[1,2]])', '[1,2]'),
            ('Complex', 'redundant_connection_dfs([[1,2],[2,3],[3,4],[1,4],[1,5]])', '[1,4]')],
        graph=lambda args: pairs_graph(args[0], directed=False),
        viz=[{'t': 'graph', 'cur': ['node'], 'act': ['target'], 'done': ['visited'],
              'ecur': [['u', 'v']], 'edone': {'adj': 'graph'},
              'title': 'connectivity check (green edges = already added; orange = candidate)'},
             {'t': 'map', 'v': 'graph', 'title': 'graph (accepted edges only)'},
             {'t': 'seq', 'v': 'visited', 'mode': 'list', 'title': 'visited (current DFS path; removed on backtrack)'},
             {'t': 'values', 'vs': ['u', 'v', 'node', 'target']},
             {'t': 'calltree', 'title': 'DFS reachability calls'}]),
    '11.5': dict(
        ex=[('Normal', 'network_delay([[2,1,1],[2,3,1],[3,4,1]], 4, 2)', '2'),
            ('Edge: unreachable', 'network_delay([[1,2,1]], 2, 2)', '-1'),
            ('Complex: cheaper detour', 'network_delay([[1,2,10],[1,3,1],[3,2,1]], 3, 1)', '2')],
        graph=lambda args: pairs_graph(args[0], n=args[1], start=1),
        viz=[{'t': 'graph', 'cur': ['node'], 'done': ['visited'], 'pend': [['min_heap', 1]],
              'ecur': [['node', 'neighbor']]},
             {'t': 'heap', 'v': 'min_heap', 'title': 'min_heap of (time, node)'},
             {'t': 'values', 'vs': ['curr_time', 'res']}]),
    '11.6': dict(
        ex=[('Normal', 'cheapest_flight(3, [[0,1,100],[1,2,100],[0,2,500]], 0, 2, 1)', '200'),
            ('Edge: no stops', 'cheapest_flight(3, [[0,1,100],[1,2,100],[0,2,500]], 0, 2, 0)', '500'),
            ('Complex', 'cheapest_flight(4, [[0,1,100],[1,2,100],[2,0,100],[1,3,600],[2,3,200]], 0, 3, 1)',
             '700')],
        graph=lambda args: pairs_graph(args[1], n=args[0]),
        viz=[{'t': 'graph', 'cur': ['v'], 'act': ['u'], 'ecur': [['u', 'v']]},
             {'t': 'array', 'v': 'costs', 'ptr': [['u', 'blue']], 'title': 'costs (previous round)'},
             {'t': 'array', 'v': 'updated_costs', 'ptr': [['v', 'orange']]}]),
    '11.7': dict(
        ex=[('Normal', "merge_schedules(['A','B','C'], ['X','B','Z'])", "['A','X','B','C','Z']"),
            ('Edge: conflict', "merge_schedules(['A','B'], ['B','A'])", 'None'),
            ('Complex: two anchors', "merge_schedules(['A','B','C','D'], ['B','X','D'])", None)],
        graph=lambda args: schedule_graph(args[0], args[1]),
        viz=[{'t': 'graph', 'cur': ['node', 'u'], 'act': ['neighbor', 'v'], 'pend': [['queue', None]],
              'done': ['res'], 'ecur': [['u', 'v'], ['node', 'neighbor']], 'edone': {'adj': 'graph'}},
             {'t': 'map', 'v': 'indegree'},
             {'t': 'seq', 'v': 'queue', 'mode': 'queue'},
             {'t': 'seq', 'v': 'res', 'mode': 'list'}]),
    '11.7-scan': dict(
        ex=[('Normal', "merge_schedules_scan(['A','B','C'], ['X','B','Z'])", "['A','X','B','C','Z']"),
            ('Edge: conflict', "merge_schedules_scan(['A','B'], ['B','A'])", 'None'),
            ('Complex: two anchors', "merge_schedules_scan(['A','B','C','D'], ['B','X','D'])", "['A','B','C','X','D']")],
        viz=[{'t': 'array', 'v': 's1', 'focus': [['event', 'orange']], 'title': 's1 (current event)'},
             {'t': 'array', 'v': 's2', 'ptr': [['j', 'blue']], 'title': 's2 (next unmerged event)'},
             {'t': 'map', 'v': 'common', 'title': 'common events (must appear in the same order)'},
             {'t': 'seq', 'v': 'res', 'mode': 'list', 'title': 'merged schedule'},
             {'t': 'values', 'vs': ['event', 'j']}]),
    '12.1': dict(
        ex=[('Normal', 'rob([2,7,9,3,1])', '12'),
            ('Edge: one house', 'rob([5])', '5'),
            ('Complex: skip two', 'rob([2,1,1,2])', '4')],
        viz=[{'t': 'array', 'v': 'nums', 'iter': 'for value in nums'},
             {'t': 'values', 'vs': ['two_back', 'one_back', 'current']}]),
    '12.2': dict(
        ex=[('Normal', 'coin_change([1,2,5], 11)', '3'),
            ('Edge: impossible', 'coin_change([2], 3)', '-1'),
            ('Complex: greedy fails', 'coin_change([1,3,4], 6)', '2')],
        viz=[{'t': 'array', 'v': 'dp', 'ptr': [['total', 'orange'], ['dep', 'blue']], 'title': 'dp[total]'},
             {'t': 'array', 'v': 'coins', 'focus': [['coin', 'orange']]}],
        derived={'dep': 'total - coin if total >= coin else None'}),
    '12.3': dict(
        ex=[('Normal', 'lis_length([10,9,2,5,3,7,101,18])', '4'),
            ('Edge: one value', 'lis_length([9])', '1'),
            ('Complex: repeats', 'lis_length([0,1,0,3,2,3])', '4')],
        viz=[{'t': 'array', 'v': 'nums', 'ptr': [['i', 'orange'], ['j', 'blue']]},
             {'t': 'array', 'v': 'dp', 'ptr': [['i', 'orange'], ['j', 'blue']]}]),
    '12.4': dict(
        ex=[('Normal', "word_break('leetcode', ['leet','code'])", 'True'),
            ('Edge: no word', "word_break('a', ['b'])", 'False'),
            ('Complex: dead end', "word_break('catsandog', ['cats','dog','sand','and','cat'])", 'False')],
        viz=[{'t': 'array', 'v': 's', 'chars': True, 'ptr': [['i', 'orange']], 'win': ['i', 'end']},
             {'t': 'array', 'v': 'dp', 'ptr': [['i', 'orange'], ['next_i', 'blue']], 'title': 'dp[i]: s[i:] breakable'},
             {'t': 'values', 'vs': ['word']}],
        derived={'end': 'i + len(word) - 1', 'next_i': 'i + len(word) if i + len(word) <= len(s) else None'}),
    '12.5': dict(
        ex=[('Normal', "lcs_length('abcde', 'ace')", '3'),
            ('Edge: nothing common', "lcs_length('abc', 'def')", '0'),
            ('Complex', "lcs_length('abcbdab', 'bdcab')", '4')],
        viz=[{'t': 'grid', 'v': 'dp', 'cells': [['cell', 'orange'], ['deps', 'blue']],
              'rowL': 'text1', 'colL': 'text2'}],
        derived={'cell': '[i, j]',
                 'deps': '[[i + 1, j + 1]] if text1[i] == text2[j] else [[i, j + 1], [i + 1, j]]'}),
    '13.1': dict(
        ex=[('Normal', 'merge_intervals([[1,3],[2,6],[8,10],[15,18]])', '[[1,6],[8,10],[15,18]]'),
            ('Edge: touching', 'merge_intervals([[1,4],[4,5]])', '[[1,5]]'),
            ('Complex: unsorted & nested', 'merge_intervals([[2,6],[1,3],[8,10],[9,12],[3,4]])',
             '[[1,6],[8,12]]')],
        viz=[{'t': 'intervals', 'rows': [['intervals', 'input'], ['res', 'res (merged)']],
              'cur': ['start', 'end']}]),
    '13.2': dict(
        ex=[('Normal', 'insert_interval([[1,3],[6,9]], [2,5])', '[[1,5],[6,9]]'),
            ('Edge: empty', 'insert_interval([], [2,4])', '[[2,4]]'),
            ('Complex: absorbs three', 'insert_interval([[1,2],[3,5],[6,7],[8,10],[12,16]], [4,8])',
             '[[1,2],[3,10],[12,16]]')],
        viz=[{'t': 'intervals', 'rows': [['intervals', 'input'], ['new_iv', 'new (growing)'],
                                         ['res', 'res']], 'cur': ['start', 'end']}],
        derived={'new_iv': '[[new_start, new_end]]'}),
    '13.3': dict(
        ex=[('Normal', 'erase_overlap([[1,2],[2,3],[3,4],[1,3]])', '1'),
            ('Edge: touching only', 'erase_overlap([[1,2],[2,3]])', '0'),
            ('Complex', 'erase_overlap([[1,100],[11,22],[1,11],[2,12]])', '2')],
        viz=[{'t': 'intervals', 'rows': [['intervals', 'intervals (sorted)']], 'cur': ['start', 'end'],
              'marks': ['prev_end']},
             {'t': 'values', 'vs': ['prev_end', 'res']}]),
    '13.4': dict(
        ex=[('Normal', 'can_jump([2,3,1,1,4])', 'True'),
            ('Edge: one index', 'can_jump([0])', 'True'),
            ('Complex: blocked', 'can_jump([3,2,1,0,4])', 'False')],
        viz=[{'t': 'array', 'v': 'nums', 'ptr': [['i', 'orange'], ['goal', 'green']], 'reach': ['i']},
             {'t': 'values', 'vs': ['goal']}]),
    '14.1': dict(
        ex=[('Normal', 'spiral_order([[1,2,3],[4,5,6],[7,8,9]])', '[1,2,3,6,9,8,7,4,5]'),
            ('Edge: one cell', 'spiral_order([[1]])', '[1]'),
            ('Complex: 3x4', 'spiral_order([[1,2,3,4],[5,6,7,8],[9,10,11,12]])',
             '[1,2,3,4,8,12,11,10,9,5,6,7]')],
        viz=[{'t': 'grid', 'v': 'matrix', 'done': 'res', 'region': ['top', 'bottom', 'left', 'right']},
             {'t': 'seq', 'v': 'res', 'mode': 'list'},
             {'t': 'values', 'vs': ['top', 'bottom', 'left', 'right']}]),
    '14.2': dict(
        ex=[('Normal', 'rotate_image([[1,2],[3,4]])', '[[3,1],[4,2]]'),
            ('Edge: one cell', 'rotate_image([[7]])', '[[7]]'),
            ('Complex: 3x3', 'rotate_image([[1,2,3],[4,5,6],[7,8,9]])', '[[7,4,1],[8,5,2],[9,6,3]]')],
        out='arg0',
        viz=[{'t': 'grid', 'v': 'matrix', 'cells': [['a_cell', 'orange'], ['b_cell', 'blue']]}],
        derived={'a_cell': '[r, c] if \"row\" not in locals() else None',
                 'b_cell': '[c, r] if \"row\" not in locals() else None'}),
    '14.3': dict(
        ex=[('Normal', 'set_zeroes([[1,1,1],[1,0,1],[1,1,1]])', '[[1,0,1],[0,0,0],[1,0,1]]'),
            ('Edge: one cell', 'set_zeroes([[0]])', '[[0]]'),
            ('Complex: edge zeros', 'set_zeroes([[0,1,2,0],[3,4,5,2],[1,3,1,5]])',
             '[[0,0,0,0],[0,4,5,0],[0,3,1,0]]')],
        out='arg0',
        viz=[{'t': 'grid', 'v': 'matrix', 'cells': [['cell', 'orange'], ['row_marker', 'blue'],
                                                   ['col_marker', 'purple']]},
             {'t': 'values', 'vs': ['is_first_row_zero']}],
        derived={'cell': '[r, c]', 'row_marker': '[r, 0]', 'col_marker': '[0, c]'}),
    '14.4': dict(
        ex=[('Normal', 'rotting_oranges([[2,1,1],[1,1,0],[0,1,1]])', '4'),
            ('Edge: nothing fresh', 'rotting_oranges([[0,2]])', '0'),
            ('Complex: unreachable', 'rotting_oranges([[2,1,1],[0,1,1],[1,0,1]])', '-1')],
        viz=[{'t': 'grid', 'v': 'grid', 'cells': [['cur_cell', 'orange'], ['next_cell', 'blue']],
              'colors': {'0': 'empty', '1': 'fresh', '2': 'rotten'}},
             {'t': 'seq', 'v': 'queue', 'mode': 'queue', 'title': 'queue of (r, c)'},
             {'t': 'values', 'vs': ['fresh', 'minutes']}],
        derived={'cur_cell': '[r, c]', 'next_cell': '[nr, nc]'}),

    # ── Extension set (harder follow-ups placed after each topic's Medium problems) ──
    '1.7': dict(
        ex=[('Normal', 'num_submatrix_sum_target([[0,1,0],[1,1,1],[0,1,0]], 0)', '4'),
            ('Edge: whole matrix', 'num_submatrix_sum_target([[1,-1],[-1,1]], 0)', '5'),
            ('Complex: tall (transposed)', 'num_submatrix_sum_target([[1],[2],[-3],[3]], 0)', '2')],
        viz=[{'t': 'grid', 'v': 'matrix', 'region': ['top', 'bottom', 'first_col', 'band_col'],
              'cells': [['build_cell', 'purple']],
              'region_note': 'blue tint = band rows top..bottom, columns 0..c'},
             {'t': 'grid', 'v': 'prefix_sums',
              'cells': [['build_cell', 'purple'], ['band_cell', 'orange'], ['above_band', 'blue']],
              'title': 'prefix_sums[r][c] = sum of matrix[0..r][0..c] (prefix = orange - blue)'},
             {'t': 'map', 'v': 'counts', 'focus': [['needed_prefix', 'orange'], ['prefix', 'blue']],
              'title': 'counts: prefix sum → count'},
             {'t': 'values', 'vs': ['above', 'left', 'above_left', 'top', 'bottom', 'prefix',
                                    'needed_prefix', 'res']}],
        derived={'first_col': "0 if 'top' in locals() else None",
                 'band_col': "c if 'top' in locals() else None",
                 'build_cell': "[r, c] if 'top' not in locals() else None",
                 'band_cell': "[bottom, c] if 'bottom' in locals() else None",
                 'above_band': "[top - 1, c] if 'bottom' in locals() and top > 0 else None"}),
    '1.8': dict(
        ex=[('Normal', 'first_missing_positive([3,4,-1,1])', '2'),
            ('Edge: one value', 'first_missing_positive([1])', '2'),
            ('Complex: duplicates', 'first_missing_positive([1,1,3,3])', '2')],
        viz=[{'t': 'array', 'v': 'nums', 'ptr': [['i', 'orange'], ['j', 'blue']],
              'title': 'nums (value v belongs at index v - 1)'},
             {'t': 'values', 'vs': ['i', 'j']}]),
    '2.4': dict(
        ex=[('Normal', 'trap([0,1,0,2,1,0,1,3,2,1,2,1])', '6'),
            ('Edge: one bar', 'trap([5])', '0'),
            ('Complex: deep basin', 'trap([4,2,0,3,2,5])', '9')],
        viz=[{'t': 'array', 'v': 'height', 'bars': True, 'ptr': [['left', 'blue'], ['right', 'purple']],
              'win': ['left', 'right'], 'shade': True},
             {'t': 'values', 'vs': ['left_max', 'right_max', 'res']}]),
    '2.5': dict(
        ex=[('Normal: 4Sum', 'k_sum([1,0,-1,0,-2,2], 0, 4)', '[[-2,-1,1,2],[-2,0,0,2],[-1,0,0,1]]'),
            ('Edge: all equal', 'k_sum([2,2,2,2,2], 8, 4)', '[[2,2,2,2]]'),
            ('Complex: 3Sum duplicates', 'k_sum([-1,0,1,2,-1,-4], 0, 3)', '[[-1,-1,2],[-1,0,1]]')],
        viz=[{'t': 'calltree', 'title': 'dfs(start, k, target) calls'},
             {'t': 'array', 'v': 'values', 'ptr': [['i', 'orange'], ['left', 'blue'], ['right', 'purple']],
              'title': 'values (sorted copy)'},
             {'t': 'seq', 'v': 'subset', 'mode': 'list'},
             {'t': 'values', 'vs': ['k', 'target', 'total']},
             {'t': 'seq', 'v': 'res', 'mode': 'list'}]),
    '3.4': dict(
        ex=[('Normal', "min_window('ADOBECODEBANC', 'ABC')", "'BANC'"),
            ('Edge: impossible', "min_window('a', 'aa')", "''"),
            ('Complex: surplus first', "min_window('bba', 'ab')", "'ba'")],
        viz=[{'t': 'array', 'v': 's', 'chars': True, 'ptr': [['left', 'blue'], ['right', 'orange']],
              'win': ['left', 'right']},
             {'t': 'map', 'v': 'target_counts', 'focus': [['char', 'orange']],
              'title': 'target_counts (copies of each char in t)'},
             {'t': 'map', 'v': 'window_counts', 'focus': [['char', 'orange']],
              'title': 'window_counts (copies of each char in s[left..right])'},
             {'t': 'values', 'vs': ['have', 'need', 'res_start', 'res_len']}]),
    '3.5': dict(
        ex=[('Normal', 'subarrays_with_k_distinct([1,2,1,2,3], 2)', '7'),
            ('Edge: one value', 'subarrays_with_k_distinct([1], 1)', '1'),
            ('Complex', 'subarrays_with_k_distinct([1,2,1,3,4], 3)', '3')],
        viz=[{'t': 'calltree', 'title': 'at_most(k) - at_most(k - 1)'},
             {'t': 'array', 'v': 'nums', 'ptr': [['left', 'blue'], ['right', 'orange']],
              'win': ['left', 'right']},
             {'t': 'map', 'v': 'counts', 'title': 'counts (window)'},
             {'t': 'values', 'vs': ['limit', 'distinct', 'res']}]),
    '4.5': dict(
        ex=[('Normal', 'largest_rectangle([2,1,5,6,2,3])', '10'),
            ('Edge: two bars', 'largest_rectangle([2,4])', '4'),
            ('Complex', 'largest_rectangle([6,2,5,4,5,1,6])', '12')],
        viz=[{'t': 'array', 'v': 'heights', 'bars': True, 'ptr': [['i', 'orange']], 'pend': 'stack',
              'title': 'heights (yellow = on the stack)'},
             {'t': 'seq', 'v': 'stack', 'mode': 'stack', 'title': 'stack (indices, increasing heights)'},
             {'t': 'values', 'vs': ['height', 'width', 'res']}]),
    '4.6': dict(
        ex=[('Normal', "calculate('2*(5+5*2)/3+(6/2+8)')", '21'),
            ('Edge: one number', "calculate('42')", '42'),
            ('Complex: truncation', "calculate('7/(1-3)')", '-3')],
        viz=[{'t': 'calltree', 'title': 'evaluate(i): one call per parenthesis level'},
             {'t': 'array', 'v': 's', 'chars': True, 'ptr': [['i', 'orange']]},
             {'t': 'seq', 'v': 'stack', 'mode': 'stack', 'title': 'stack (signed terms; sum = value)'},
             {'t': 'values', 'vs': ['num', 'op']}]),
    '5.3': dict(
        ex=[('Normal', 'max_sliding_window([1,3,-1,-3,5,3,6,7], 3)', '[3,3,5,5,6,7]'),
            ('Edge: k = 1', 'max_sliding_window([1], 1)', '[1]'),
            ('Complex: late maximum', 'max_sliding_window([9,8,7,1,10], 2)', '[9,8,7,10]')],
        viz=[{'t': 'array', 'v': 'nums', 'ptr': [['i', 'orange']], 'pend': 'queue',
              'win': ['win_left', 'i'], 'title': 'nums (yellow = indices in the deque)'},
             {'t': 'seq', 'v': 'queue', 'mode': 'queue', 'title': 'queue (indices, decreasing values)'},
             {'t': 'seq', 'v': 'res', 'mode': 'list'}],
        derived={'win_left': 'max(0, i - k + 1)'}),
    '5.4': dict(
        ex=[('Normal', 'shortest_subarray([2,-1,2], 3)', '3'),
            ('Edge: impossible', 'shortest_subarray([1,2], 4)', '-1'),
            ('Complex', 'shortest_subarray([84,-37,32,40,95], 167)', '3')],
        viz=[{'t': 'array', 'v': 'nums'},
             {'t': 'array', 'v': 'prefix_sums', 'ptr': [['i', 'orange']], 'pend': 'queue',
              'title': 'prefix_sums (yellow = candidate starts in the deque)'},
             {'t': 'seq', 'v': 'queue', 'mode': 'queue'},
             {'t': 'values', 'vs': ['total', 'k', 'res']}]),
    '6.5': dict(
        ex=[('Normal', 'split_array([7,2,5,10,8], 2)', '18'),
            ('Edge: one value', 'split_array([5], 1)', '5'),
            ('Complex: k = n', 'split_array([1,4,4], 3)', '4')],
        viz=[{'t': 'array', 'v': 'caps', 'by_value': True, 'title': 'candidate caps',
              'ptr': [['left', 'blue'], ['mid', 'orange'], ['right', 'purple']],
              'win': ['left', 'right'], 'shade': True},
             {'t': 'array', 'v': 'nums', 'iter': 'for value in nums'},
             {'t': 'values', 'vs': ['cap', 'pieces', 'total', 'k', 'res']}],
        derived={'caps': 'list(range(max(nums), sum(nums) + 1))'}),
    '6.6': dict(
        ex=[('Normal: odd total', 'find_median([1,3], [2])', '2'),
            ('Edge: one empty', 'find_median([], [1])', '1'),
            ('Complex: even total', 'find_median([1,2], [3,4])', '2.5')],
        viz=[{'t': 'array', 'v': 'a', 'ptr': [['i', 'orange']], 'title': 'a (shorter): first i values go left'},
             {'t': 'array', 'v': 'b', 'ptr': [['j', 'blue']], 'title': 'b: first j values go left'},
             {'t': 'values', 'vs': ['left', 'right', 'a_left', 'a_right', 'b_left', 'b_right']}]),
    '6.7': dict(
        ex=[('Normal', 'find_min_duplicates([2,2,2,0,1])', '0'),
            ('Edge: all equal', 'find_min_duplicates([1,1])', '1'),
            ('Complex: hidden drop', 'find_min_duplicates([10,1,10,10,10])', '1')],
        viz=[{'t': 'array', 'v': 'nums', 'ptr': [['left', 'blue'], ['mid', 'orange'], ['right', 'purple']],
              'win': ['left', 'right'], 'shade': True}]),
    '7.4': dict(
        ex=[('Normal', 'reverse_k_group(linked([1,2,3,4,5]), 2)', '[2,1,4,3,5]'),
            ('Edge: single node', 'reverse_k_group(linked([1]), 1)', '[1]'),
            ('Complex: leftover group', 'reverse_k_group(linked([1,2,3,4,5]), 3)', '[3,2,1,4,5]')],
        out='linked_values',
        viz=[{'t': 'linked'}, {'t': 'values', 'vs': ['k']}]),
    '7.5': dict(
        ex=[('Normal', "run_ops('LRUCache', [2], [('put',1,1),('put',2,2),('get',1),('put',3,3),"
                       "('get',2),('put',4,4),('get',1),('get',3),('get',4)], NS)",
             '[None,None,None,1,None,-1,None,-1,3,4]'),
            ('Edge: capacity 1', "run_ops('LRUCache', [1], [('put',1,1),('put',2,2),('get',1),"
                                 "('get',2)], NS)", '[None,None,None,-1,2]'),
            ('Complex: update refreshes', "run_ops('LRUCache', [2], [('put',1,1),('put',2,2),"
                                          "('put',1,10),('put',3,3),('get',1),('get',2)], NS)",
             '[None,None,None,None,None,10,-1]')],
        viz=[{'t': 'seq', 'v': 'order', 'mode': 'list', 'title': 'recency list: (key, val), most recent first'},
             {'t': 'map', 'v': 'cache_view', 'title': 'self.cache: key → node.val'},
             {'t': 'values', 'vs': ['self.capacity', 'key']},
             {'t': 'calltree', 'title': 'operations'}],
        derived={'order': 'cache_order(self.head, self.tail)', 'cache_view': 'cache_values(self.cache)'}),
    '8.6': dict(
        ex=[('Normal', 'max_path_sum(tree([-10,9,20,None,None,15,7]))', '42'),
            ('Edge: one negative node', 'max_path_sum(tree([-3]))', '-3'),
            ('Complex', 'max_path_sum(tree([5,4,8,11,None,13,4,7,2,None,None,None,1]))', '48')],
        viz=[{'t': 'tree', 'hl': [['node', 'orange']]},
             {'t': 'calltree', 'title': 'gain(node) calls (returned value = best downward path)'},
             {'t': 'values', 'vs': ['left', 'right', 'res']}]),
    '8.7': dict(
        ex=[('Normal', 'codec_round_trip(tree([1,2,3,None,None,4,5]), NS)', '[1,2,3,None,None,4,5]'),
            ('Edge: empty tree', 'codec_round_trip(tree([]), NS)', '[]'),
            ('Complex: negatives & gaps', 'codec_round_trip(tree([-1,0,None,2]), NS)', '[-1,0,None,2]')],
        out='tree_values',
        viz=[{'t': 'tree', 'hl': [['node', 'orange'], ['root', 'blue']]},
             {'t': 'seq', 'v': 'values', 'mode': 'list', 'title': 'values (preorder tokens; # = None)'},
             {'t': 'values', 'vs': ['data', 'value']},
             {'t': 'calltree', 'title': 'serialize → dfs, then deserialize → build'}]),
    '9.4': dict(
        ex=[('Normal', "run_ops('MedianFinder', [], [('addNum',1),('addNum',2),('findMedian',),"
                       "('addNum',3),('findMedian',)], NS)", '[None,None,None,1.5,None,2]'),
            ('Edge: one value', "run_ops('MedianFinder', [], [('addNum',-5),('findMedian',)], NS)",
             '[None,None,-5]'),
            ('Complex: rebalancing', "run_ops('MedianFinder', [], [('addNum',5),('findMedian',),"
                                     "('addNum',15),('findMedian',),('addNum',1),('findMedian',),"
                                     "('addNum',3),('findMedian',)], NS)",
             '[None,None,5,None,10.0,None,5,None,4.0]')],
        viz=[{'t': 'heap', 'v': 'self.max_heap', 'title': 'self.max_heap (lower half, negated)'},
             {'t': 'heap', 'v': 'self.min_heap', 'title': 'self.min_heap (upper half)'},
             {'t': 'calltree', 'title': 'operations'}]),
    '9.5': dict(
        ex=[('Normal', 'merge_k_lists([linked([1,4,5]), linked([1,3,4]), linked([2,6])])',
             '[1,1,2,3,4,4,5,6]'),
            ('Edge: no lists', 'merge_k_lists([])', '[]'),
            ('Complex: empty list inside', 'merge_k_lists([linked([]), linked([2]), linked([1,3])])',
             '[1,2,3]')],
        out='linked_values',
        viz=[{'t': 'linked'}, {'t': 'heap', 'v': 'min_heap', 'title': 'min_heap of (value, list index, node)'}]),
    '10.5': dict(
        ex=[('Normal', 'solve_n_queens(4)', "[['.Q..','...Q','Q...','..Q.'],['..Q.','Q...','...Q','.Q..']]"),
            ('Edge: n = 1', 'solve_n_queens(1)', "[['Q']]"),
            ('Complex: no solution', 'solve_n_queens(3)', '[]')],
        viz=[{'t': 'grid', 'v': 'board', 'cells': [['cell', 'orange']], 'title': 'board (orange = r, c)'},
             {'t': 'calltree', 'title': 'dfs(r): one queen per row'},
             {'t': 'map', 'v': 'cols', 'title': 'cols'},
             {'t': 'map', 'v': 'diag', 'title': 'diag (r - c)'},
             {'t': 'map', 'v': 'anti_diag', 'title': 'anti_diag (r + c)'},
             {'t': 'seq', 'v': 'res', 'mode': 'list'}],
        derived={'cell': '[r, c]'}),
    '10.6': dict(
        ex=[('Normal', "find_words([['o','a','a','n'],['e','t','a','e'],['i','h','k','r'],['i','f','l','v']], "
                       "['oath','pea','eat','rain'])", "['eat','oath']"),
            ('Edge: cell reuse', "find_words([['a','b'],['c','d']], ['abcb'])", '[]'),
            ('Complex: shared prefixes', "find_words([['a','b'],['c','d']], ['ab','abdc','ac','b'])",
             "['ab','abdc','ac','b']")],
        norm='sorted',
        viz=[{'t': 'grid', 'v': 'board', 'cells': [['cell', 'orange'], ['next_cell', 'blue']],
              'title': "board ('#' = on the current path)"},
             {'t': 'seq', 'v': 'children', 'mode': 'list', 'title': 'trie children of the current node'},
             {'t': 'calltree', 'title': 'dfs(r, c, parent) calls'},
             {'t': 'seq', 'v': 'res', 'mode': 'list'}],
        derived={'cell': '[r, c]', 'next_cell': '[nr, nc]', 'children': 'sorted(node)'}),
    '11.8': dict(
        ex=[('Normal', "alien_order(['wrt','wrf','er','ett','rftt'])", "'wertf'"),
            ('Edge: prefix last', "alien_order(['abc','ab'])", "''"),
            ('Complex: cycle', "alien_order(['z','x','z'])", "''")],
        graph=lambda args: alien_graph(args[0]),
        viz=[{'t': 'graph', 'cur': ['node', 'u'], 'act': ['neighbor', 'v'], 'pend': [['queue', None]],
              'done': ['res'], 'ecur': [['u', 'v'], ['node', 'neighbor']], 'edone': {'adj': 'graph'},
              'title': 'letters (edge u → v: u comes first)'},
             {'t': 'values', 'vs': ['first', 'second']},
             {'t': 'map', 'v': 'indegree'},
             {'t': 'seq', 'v': 'queue', 'mode': 'queue'},
             {'t': 'seq', 'v': 'res', 'mode': 'list'}]),
    '11.9': dict(
        ex=[('Normal', 'num_islands_ii(3, 3, [[0,0],[0,1],[1,2],[2,1]])', '[1,1,2,3]'),
            ('Edge: one cell', 'num_islands_ii(1, 1, [[0,0]])', '[1]'),
            ('Complex: four merge', 'num_islands_ii(3, 3, [[0,1],[1,0],[1,2],[2,1],[1,1]])', '[1,2,3,4,1]')],
        viz=[{'t': 'grid', 'v': 'land', 'cells': [['cell', 'orange'], ['neighbor', 'blue']],
              'colors': {'1': 'land', '0': 'water'}, 'title': 'grid (green = land added so far)'},
             {'t': 'map', 'v': 'parent', 'title': 'parent: cell → parent cell'},
             {'t': 'values', 'vs': ['islands']},
             {'t': 'seq', 'v': 'res', 'mode': 'list'}],
        derived={'land': 'land_grid(m, n, parent)'}),
    '11.10': dict(
        ex=[('Normal', 'minimum_effort_path([[1,2,2],[3,8,2],[5,3,5]])', '2'),
            ('Edge: one cell', 'minimum_effort_path([[5]])', '0'),
            ('Complex', 'minimum_effort_path([[1,2,3],[3,8,4],[5,3,5]])', '1')],
        viz=[{'t': 'grid', 'v': 'heights', 'cells': [['cur_cell', 'orange'], ['next_cell', 'blue'], ['visited', 'green']],
              'title': 'heights (green = visited, minimum effort known)'},
             {'t': 'heap', 'v': 'min_heap', 'title': 'min_heap of (effort, r, c)'},
             {'t': 'values', 'vs': ['curr_effort', 'new_effort']}],
        derived={'cur_cell': '[r, c]', 'next_cell': '[nr, nc]'}),
    '12.6': dict(
        ex=[('Normal', 'max_envelopes([[5,4],[6,4],[6,7],[2,3]])', '3'),
            ('Edge: all equal', 'max_envelopes([[1,1],[1,1],[1,1]])', '1'),
            ('Complex: equal widths', 'max_envelopes([[4,5],[4,6],[6,7],[2,3],[1,1]])', '4')],
        viz=[{'t': 'array', 'v': 'envelopes', 'iter': 'for _, height in envelopes',
              'title': 'envelopes (sorted: width ↑, height ↓)'},
             {'t': 'array', 'v': 'tails', 'ptr': [['i', 'orange']],
              'title': 'tails[i] = smallest last height of a chain of length i + 1'},
             {'t': 'values', 'vs': ['height', 'i']}]),
    '12.7': dict(
        ex=[('Normal', "edit_distance('horse', 'ros')", '3'),
            ('Edge: empty source', "edit_distance('', 'abc')", '3'),
            ('Complex', "edit_distance('intention', 'execution')", '5')],
        viz=[{'t': 'array', 'v': 'word1', 'chars': True, 'ptr': [['i_char', 'orange']]},
             {'t': 'array', 'v': 'word2', 'chars': True, 'ptr': [['j_char', 'blue']]},
             {'t': 'array', 'v': 'dp', 'ptr': [['j', 'blue']], 'title': 'dp (previous row, i - 1)'},
             {'t': 'array', 'v': 'new_dp', 'ptr': [['j', 'orange']], 'title': 'new_dp (row i)'}],
        derived={'i_char': 'i - 1', 'j_char': 'j - 1'}),
    '12.8': dict(
        ex=[('Normal', 'max_coins([3,1,5,8])', '167'),
            ('Edge: one balloon', 'max_coins([7])', '7'),
            ('Complex', 'max_coins([2,4,3])', '33')],
        viz=[{'t': 'array', 'v': 'values', 'ptr': [['left', 'blue'], ['k', 'orange'], ['right', 'purple']],
              'title': 'values (padded with 1 at both ends)'},
             {'t': 'grid', 'v': 'dp', 'cells': [['cell', 'orange'], ['deps', 'blue']],
              'title': 'dp[left][right] (blue = dp[left][k] and dp[k][right])'},
             {'t': 'values', 'vs': ['length', 'coins']}],
        derived={'cell': '[left, right]', 'deps': '[[left, k], [k, right]]'}),
    '13.5': dict(
        ex=[('Normal', 'employee_free_time([[[1,3],[6,7]],[[2,4]],[[2,5],[9,12]]])', '[[5,6],[7,9]]'),
            ('Edge: touching', 'employee_free_time([[[1,2]],[[2,3]]])', '[]'),
            ('Complex', 'employee_free_time([[[1,2],[5,6]],[[1,3]],[[4,10]]])', '[[3,4]]')],
        viz=[{'t': 'intervals', 'rows': [['busy', 'busy (all employees)'], ['res', 'res (free)']],
              'cur': ['start', 'end'], 'marks': ['prev_end']},
             {'t': 'heap', 'v': 'min_heap', 'title': 'min_heap of (start, employee, interval index)'}],
        derived={'busy': 'all_intervals(schedule)'}),
    '13.6': dict(
        ex=[('Normal', 'min_meeting_rooms([[0,30],[5,10],[15,20]])', '2'),
            ('Edge: touching', 'min_meeting_rooms([[1,5],[5,10]])', '1'),
            ('Complex', 'min_meeting_rooms([[1,5],[2,6],[3,7],[6,8]])', '3')],
        viz=[{'t': 'intervals', 'rows': [['intervals', 'meetings']], 'marks': ['time']},
             {'t': 'array', 'v': 'events', 'iter': 'for time, delta in events',
              'title': 'events (time, +1 start / -1 end)'},
             {'t': 'values', 'vs': ['rooms', 'res']}]),
    '13.7': dict(
        ex=[('Normal', 'min_jumps([2,3,1,1,4])', '2'),
            ('Edge: one index', 'min_jumps([0])', '0'),
            ('Complex: short hops', 'min_jumps([1,2,1,1,1])', '3')],
        viz=[{'t': 'array', 'v': 'nums', 'ptr': [['i', 'orange'], ['curr_end', 'blue'], ['farthest', 'green']]},
             {'t': 'values', 'vs': ['res', 'curr_end', 'farthest']}]),
    '14.5': dict(
        ex=[('Normal', "maximal_rectangle([list('10100'),list('10111'),list('11111'),list('10010')])", '6'),
            ('Edge: one zero', "maximal_rectangle([['0']])", '0'),
            ('Complex: plus shape', "maximal_rectangle([list('0110'),list('1111'),list('0110')])", '6')],
        viz=[{'t': 'grid', 'v': 'matrix', 'cells': [['cell', 'orange']], 'colors': {'1': 'land', '0': 'water'}},
             {'t': 'array', 'v': 'heights', 'bars': True, 'ptr': [['i', 'orange']], 'pend': 'stack',
              'title': 'heights (row histogram; yellow = on the stack)'},
             {'t': 'seq', 'v': 'stack', 'mode': 'stack'},
             {'t': 'values', 'vs': ['height', 'width', 'res']}],
        derived={'cell': '[r, c]'}),
    '14.6': dict(
        ex=[('Normal', 'shortest_path_obstacles([[0,0,0],[1,1,0],[0,0,0],[0,1,1],[0,0,0]], 1)', '6'),
            ('Edge: walled in', 'shortest_path_obstacles([[0,1,1],[1,1,1],[1,0,0]], 1)', '-1'),
            ('Complex: break one wall', 'shortest_path_obstacles([[0,1,0],[0,1,0],[0,0,0]], 1)', '4')],
        viz=[{'t': 'grid', 'v': 'grid', 'cells': [['cur_cell', 'orange'], ['next_cell', 'blue']],
              'colors': {'1': 'rotten', '0': 'empty'}, 'title': 'grid (1 = obstacle)'},
             {'t': 'seq', 'v': 'queue', 'mode': 'queue', 'title': 'queue of (r, c, remaining)'},
             {'t': 'values', 'vs': ['steps', 'remaining', 'new_remaining']}],
        derived={'cur_cell': '[r, c]', 'next_cell': '[nr, nc]'}),
    '14.7': dict(
        ex=[('Normal', 'game_of_life([[0,1,0],[0,0,1],[1,1,1],[0,0,0]])', '[[0,0,0],[1,0,1],[0,1,1],[0,1,0]]'),
            ('Edge: lone cell', 'game_of_life([[1]])', '[[0]]'),
            ('Complex: blinker', 'game_of_life([[0,1,0],[0,1,0],[0,1,0]])', '[[0,0,0],[1,1,1],[0,0,0]]')],
        out='arg0',
        viz=[{'t': 'grid', 'v': 'board', 'cells': [['cell', 'orange'], ['next_cell', 'blue']],
              'title': 'board (bit 0 = now, bit 1 = next: 2 = born, 3 = survives)'},
             {'t': 'values', 'vs': ['live', 'is_alive']}],
        derived={'cell': '[r, c]', 'next_cell': '[nr, nc]'}),
    '15.1': dict(
        ex=[('Normal', 'nms([[0,0,10,10],[1,1,11,11],[20,20,30,30],[0,0,10,9]], [0.9,0.8,0.7,0.95], 0.5)',
             '[3,2]'),
            ('Edge: one box', 'nms([[0,0,2,2]], [0.5], 0.5)', '[0]'),
            ('Complex: chain of overlaps', 'nms([[0,0,4,4],[2,0,6,4],[4,0,8,4]], [0.9,0.8,0.7], 0.3)',
             '[0,2]')],
        viz=[{'t': 'plane', 'boxes': 'boxes', 'keep': 'res', 'labels': 'scores',
              'hl': [['i', 'orange'], ['a', 'orange'], ['b', 'blue']],
              'title': 'boxes (green = kept · orange = candidate · blue = kept box compared)'},
             {'t': 'seq', 'v': 'order', 'mode': 'list', 'title': 'order (indices by score, high → low)'},
             {'t': 'seq', 'v': 'res', 'mode': 'list'},
             {'t': 'values', 'vs': ['overlap_w', 'overlap_h', 'inter', 'union']}]),
    '15.2': dict(
        ex=[('Normal', 'cluster_points([[0,0],[0.5,0],[3,3],[3.4,3.2],[10,10]], 1)', '[[0,1],[2,3],[4]]'),
            ('Edge: exactly d apart', 'cluster_points([[0,0],[1,0]], 1)', '[[0],[1]]'),
            ('Complex: chain across cells', 'cluster_points([[0,0],[0.9,0],[1.8,0],[2.7,0.3]], 1)',
             '[[0,1,2,3]]')],
        viz=[{'t': 'plane', 'points': 'points', 'group': 'roots', 'cell': 'd',
              'hl': [['i', 'orange'], ['j', 'blue']],
              'title': 'points (fill = current cluster · dashed grid = hash cells of side d)'},
             {'t': 'map', 'v': 'cells', 'title': 'cells: grid cell → point indices'},
             {'t': 'array', 'v': 'parent', 'ptr': [['i', 'orange'], ['j', 'blue']]},
             {'t': 'values', 'vs': ['cell', 'neighbor_cell', 'dist_sq']}],
        derived={'roots': 'roots_of(parent)'}),
}

SUDOKU_VALID = [list(r) for r in [
    '53..7....', '6..195...', '.98....6.', '8...6...3', '4..8.3..1',
    '7...2...6', '.6....28.', '...419..5', '....8..79']]
SUDOKU_BOX_CONFLICT = [list(r) for r in [
    '5........', '.5.......', '.........', '.........', '.........',
    '.........', '.........', '.........', '.........']]


# ── Notebook parsing ─────────────────────────────────────────────────────────

def comment_sections(src: str) -> dict:
    """Parse '# Key: text' sections with '#   ' continuation lines."""
    sections, key = {}, None
    for line in src.split('\n'):
        if not line.startswith('#'):
            break
        match = re.match(r'# ([A-Z][\w /-]*?): ?(.*)', line)
        if match and not line.startswith('#   '):
            key = match.group(1)
            sections[key] = match.group(2).strip()
        elif key and line.startswith('#   '):
            # An example's continuation line is its explanation: keep it on its own line.
            joiner = '\n' if key.startswith('Example') else ' '
            sections[key] += joiner + line[4:].strip()
    return sections


def complexity_entries(header: str) -> list:
    """Parse '# Time|Space|Auxiliary space|Output space complexity - O(..)' entries with reason lines."""
    entries, is_open = [], False
    for line in header.split('\n')[1:]:
        match = re.match(r'# ((?:Time|Space|Auxiliary space|Output space) complexity) - (.*)', line)
        if match:
            entries.append([match.group(1), match.group(2), ''])
            is_open = True
        elif is_open and line.startswith('#   '):
            entries[-1][2] = (entries[-1][2] + ' ' + line[4:].strip()).strip()
        else:
            # Any other section ends the entry, so its continuation lines stay out of the reason.
            is_open = False
    return entries


def load_problems() -> list:
    nb = json.loads(NOTEBOOK_PATH.read_text())
    cells = nb['cells']
    problems, topic = [], ''
    meta, task = '', {}
    for index, cell in enumerate(cells):
        src = ''.join(cell['source'])
        if cell['cell_type'] == 'markdown':
            match = re.search(r'^## (\d+)\. (.+)$', src, flags=re.M)
            if match:
                topic = f'{match.group(1)}. {match.group(2)}'
            if re.search(r'^### \d+\.\d+ ', src, flags=re.M):
                meta, task = src, {}
            continue
        # Core stubs use '# Task:' sections; extension stubs use one '# Interviewer:' paragraph.
        if src.startswith(('# Task:', '# Interviewer:')):
            task = comment_sections(src)
        match = re.match(r'# ── Solution (\S+): (.*) ──', src)
        if not match:
            continue
        label, title = match.groups()
        tier = re.search(r'\*\*(.+?)\*\*', meta)
        link = re.search(r'\((https://leetcode[^)]+)\)', meta)
        code_start = re.search(r'^(def |class )', src, flags=re.M).start()
        # Module-level private helpers (def _name) are test oracles, not part of the solution.
        tests_start = re.search(r'^(# Tests|def _)', src, flags=re.M).start()
        header = src[:code_start].strip()
        code = src[code_start:tests_start].rstrip() + '\n'
        problems.append({
            'label': label, 'title': title, 'topic': topic,
            'tier': tier.group(1) if tier else '', 'link': link.group(1) if link else '',
            'task': task, 'header': header, 'code': code,
            'complexity': complexity_entries(header),
            'notes': comment_sections(header.split('\n', 1)[1] if '\n' in header else ''),
        })
    setup = next(''.join(cell['source']) for cell in cells
                 if cell['cell_type'] == 'code' and 'def mark_passed(' in ''.join(cell['source']))
    return problems, setup


# ── Static code analysis ─────────────────────────────────────────────────────

def analyze_code(code: str) -> dict:
    tree = ast.parse(code)
    headers, spans = {}, {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.stmt):
            continue
        if isinstance(node, (ast.If, ast.While, ast.For)):
            body = (node.body[0].lineno, node.body[-1].end_lineno)
            info = {'body': body}
            if isinstance(node, ast.For):
                info['kind'] = 'for'
                info['targets'] = [n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)]
                info['iter'] = ast.unparse(node.iter)
            else:
                info['kind'] = 'while' if isinstance(node, ast.While) else 'if'
                info['test'] = node.test
                info['src'] = ast.unparse(node.test)
            headers[node.lineno] = info
            spans[node.lineno] = [node.lineno, node.body[0].lineno - 1]
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            spans[node.lineno] = [node.lineno, node.body[0].lineno - 1]
        else:
            spans[node.lineno] = [node.lineno, node.end_lineno]
    calcs = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.Return)) and node.value is not None:
            if not isinstance(node.value, ast.Constant):
                calcs[node.lineno] = node
    comments = {}
    for token in tokenize.generate_tokens(io.StringIO(code).readline):
        if token.type == tokenize.COMMENT:
            comments[token.start[0]] = token.string.lstrip('#').strip()
    for line, info in headers.items():
        if line in spans:
            spans[line][1] = max(spans[line][0], spans[line][1])
    return {'headers': headers, 'spans': spans, 'calcs': calcs, 'comments': comments}


def is_safe(expr: ast.AST) -> bool:
    for node in ast.walk(expr):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in SAFE_CALLS:
                continue
            if isinstance(func, ast.Attribute) and func.attr in SAFE_METHODS:
                continue
            return False
        if isinstance(node, (ast.Lambda, ast.NamedExpr, ast.Yield, ast.Await)):
            return False
    return True


def sub_expressions(expr: ast.AST) -> list:
    """Interesting operands to show with concrete values."""
    seen, out = set(), []
    for node in ast.walk(expr):
        if isinstance(node, (ast.Name, ast.Subscript, ast.Attribute, ast.BinOp, ast.Call)):
            if isinstance(node, ast.Call) and not is_safe(node):
                continue
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) and \
                    isinstance(getattr(node, 'parent', None), ast.Call):
                continue
            text = ast.unparse(node)
            if text in seen or text in ('float', 'heapq', 'len', 'max', 'min'):
                continue
            seen.add(text)
            out.append((text, node))
    return out[:7]


# ── Serialization ────────────────────────────────────────────────────────────

class Serializer:
    def __init__(self, object_types):
        self.object_types = object_types
        self.oids = {}
        self.keep = []

    def oid(self, obj) -> int:
        key = id(obj)
        if key not in self.oids:
            self.oids[key] = len(self.oids) + 1
            self.keep.append(obj)
        return self.oids[key]

    def value(self, v, objs: dict, depth: int = 0):
        if depth > 12:
            return '…'
        if v is None or isinstance(v, (bool, int, str)):
            return v
        if isinstance(v, float):
            return {'$f': repr(v)}  # keep Python's float repr (1.0, inf)
        if isinstance(v, tuple):
            return {'$t': [self.value(x, objs, depth + 1) for x in v]}
        if isinstance(v, list):
            return [self.value(x, objs, depth + 1) for x in v]
        if isinstance(v, deque):
            return {'$q': [self.value(x, objs, depth + 1) for x in v]}
        if isinstance(v, dict):
            kind = 'Counter' if isinstance(v, Counter) else (
                'defaultdict' if isinstance(v, defaultdict) else 'dict')
            return {'$d': [[self.value(k, objs, depth + 1), self.value(x, objs, depth + 1)]
                           for k, x in v.items()], 'k': kind}
        if isinstance(v, (set, frozenset)):
            items = sorted(v, key=lambda x: (str(type(x)), repr(x)))
            return {'$s': [self.value(x, objs, depth + 1) for x in items]}
        if isinstance(v, self.object_types):
            oid = self.oid(v)
            if oid not in objs:
                objs[oid] = None
                fields = {}
                for name in ('val', 'next', 'random', 'left', 'right', 'neighbors'):
                    if hasattr(v, name):
                        fields[name] = self.value(getattr(v, name), objs, depth + 1)
                objs[oid] = {'t': type(v).__name__, 'f': fields}
            return {'$r': oid}
        return {'$x': type(v).__name__}

    def locals_of(self, frame, objs: dict) -> dict:
        out = {}
        for name, v in frame.f_locals.items():
            if isinstance(v, (types.FunctionType, types.ModuleType, type, types.BuiltinFunctionType)):
                continue
            if name == 'self' and hasattr(v, '__dict__'):
                for attr, attr_value in vars(v).items():
                    out[f'self.{attr}'] = self.value(attr_value, objs)
                continue
            out[name] = self.value(v, objs)
        return out


def short(v, limit: int = 28) -> str:
    """Compact text for call-stack labels."""
    if isinstance(v, (types.FunctionType, type)):
        return v.__name__
    if hasattr(v, 'val') and not isinstance(v, (int, str)):
        text = f'⟨{v.val}⟩'
    elif isinstance(v, deque):
        text = repr(list(v))
    else:
        text = repr(v)
    return text if len(text) <= limit else text[:limit - 1] + '…'


# ── Tracing ──────────────────────────────────────────────────────────────────

class Tracer:
    def __init__(self, analysis: dict, derived: dict, serializer: Serializer):
        self.analysis = analysis
        self.derived = {name: compile(expr, '<derived>', 'eval') for name, expr in derived.items()}
        self.ser = serializer
        self.events = []
        self.fids = {}
        self.keep = []
        self.overflow = False

    def is_user(self, frame) -> bool:
        return (frame.f_code.co_filename == SOLUTION_FILE
                and frame.f_code.co_name not in SKIP_CODE_NAMES)

    def fid(self, frame) -> int:
        key = id(frame)
        if key not in self.fids:
            self.fids[key] = len(self.fids) + 1
            self.keep.append(frame)
        return self.fids[key]

    def global_trace(self, frame, event, arg):
        if event == 'call' and self.is_user(frame):
            self.record(frame, 'call', None)
            return self.local_trace
        return None

    def local_trace(self, frame, event, arg):
        if event in ('line', 'return'):
            self.record(frame, event, arg)
        return self.local_trace

    def stack_of(self, frame) -> list:
        stack = []
        while frame is not None:
            if self.is_user(frame):
                stack.append(frame)
            frame = frame.f_back
        return stack[::-1]

    def merged_ns(self, stack: list, frame) -> dict:
        ns = dict(stack[0].f_locals)
        ns.update(frame.f_locals)
        # Derived visualization values can distinguish outer scan coordinates from helper locals.
        ns['_outer'] = dict(stack[0].f_locals)
        return ns

    def safe_eval(self, expr, frame, ns):
        try:
            code = expr if isinstance(expr, types.CodeType) else compile(
                ast.Expression(expr), '<eval>', 'eval')
            return True, eval(code, frame.f_globals, ns)
        except Exception:
            return False, None

    def evaluate(self, node, frame, ns, objs) -> dict:
        info = {'src': ast.unparse(node)}
        if not is_safe(node):
            return info
        ok, value = self.safe_eval(node, frame, ns)
        if ok:
            info['val'] = self.ser.value(value, objs)
        subs = []
        for text, sub in sub_expressions(node):
            if text == info['src']:
                continue
            ok, sub_value = self.safe_eval(sub, frame, ns)
            if ok and not isinstance(sub_value, (types.FunctionType, types.ModuleType, type,
                                                 types.BuiltinFunctionType)):
                subs.append([text, self.ser.value(sub_value, objs)])
        info['subs'] = subs
        return info

    def record(self, frame, event, arg):
        if len(self.events) > MAX_FRAMES * 2:
            self.overflow = True
            return
        stack = self.stack_of(frame)
        objs = {}
        views = {}
        for f in stack:
            fid = self.fid(f)
            ns = self.merged_ns(stack, f)
            derived = {}
            for name, code in self.derived.items():
                ok, value = self.safe_eval(code, f, ns)
                if ok and value is not None:
                    derived[name] = self.ser.value(value, objs)
            args = [n for n in f.f_code.co_varnames[:f.f_code.co_argcount] if n != 'self']
            views[fid] = {
                'loc': self.ser.locals_of(f, objs),
                'line': f.f_lineno,
                'fn': f.f_code.co_name,
                'args': ', '.join(f'{n}={short(f.f_locals.get(n))}' for n in args),
                'derived': derived,
            }
        entry = {'kind': event, 'fid': self.fid(frame), 'line': frame.f_lineno,
                 'stack': [self.fid(f) for f in stack], 'views': views, 'objs': objs}
        if event == 'return':
            entry['ret'] = self.ser.value(arg, objs)
        if event == 'line':
            ns = self.merged_ns(stack, frame)
            header = self.analysis['headers'].get(frame.f_lineno)
            if header and header['kind'] in ('if', 'while'):
                entry['cond'] = self.evaluate(header['test'], frame, ns, objs)
            calc = self.analysis['calcs'].get(frame.f_lineno)
            if calc is not None:
                entry['calc'] = self.evaluate(calc.value, frame, ns, objs)
                if isinstance(calc, ast.AugAssign):
                    entry['calc']['op'] = type(calc.op).__name__
                    target = ast.unparse(calc.target)
                    ok, old = self.safe_eval(calc.target if is_safe(calc.target) else ast.Constant(None),
                                             frame, ns)
                    if ok and is_safe(calc.target):
                        entry['calc']['target'] = [target, self.ser.value(old, objs)]
        self.events.append(entry)


def build_frames(tracer: Tracer, analysis: dict) -> list:
    events = tracer.events
    headers = analysis['headers']

    def view(event, fid):
        v = event['views'][fid]
        stack = event['stack'][:event['stack'].index(fid) + 1]
        base = stack[0]
        outer = event['views'][base]['loc'] if base != fid else {}
        return {
            'fid': fid, 'fn': v['fn'], 'loc': v['loc'], 'out': outer,
            'outfn': event['views'][base]['fn'] if base != fid else '',
            'derived': v['derived'], 'objs': event['objs'],
            'stack': [[f, event['views'][f]['fn'], event['views'][f]['args']] for f in stack],
        }

    frames = []
    for i, event in enumerate(events):
        nxt = events[i + 1] if i + 1 < len(events) else event
        if event['kind'] == 'call':
            frame = view(event, event['fid'])
            frame.update(k='call', l=event['line'])
        elif event['kind'] == 'line':
            target = nxt if event['fid'] in nxt['views'] else event
            frame = view(target, event['fid'])
            frame.update(k='line', l=event['line'])
            header = headers.get(event['line'])
            if header:
                outcome = None
                for later in events[i + 1:]:
                    if later['fid'] != event['fid'] or later['kind'] == 'call':
                        continue
                    lo, hi = header['body']
                    outcome = later['kind'] == 'line' and lo <= later['line'] <= hi
                    break
                cond = dict(event.get('cond', {}))
                if header['kind'] == 'for':
                    cond = {'src': header['iter'], 'targets': header['targets']}
                if header['kind'] != 'for' and 'val' in cond and outcome is not None:
                    assert bool_of(cond['val']) == outcome, ('condition mismatch', event['line'])
                cond.update(kind=header['kind'], ok=outcome)
                frame['cond'] = cond
            if 'calc' in event:
                frame['calc'] = event['calc']
        else:
            frame = view(event, event['fid'])
            frame.update(k='ret', l=event['line'], ret=event['ret'])
            frames.append(frame)
            if len(event['stack']) > 1:
                caller = event['stack'][-2]
                target = nxt if caller in nxt['views'] else event
                frame = view(target, caller)
                frame.update(k='resume', l=event['views'][caller]['line'], ret=event['ret'],
                             callee=event['views'][event['fid']]['fn'])
            else:
                continue
        frames.append(frame)
    return frames


def bool_of(serialized) -> bool:
    if isinstance(serialized, dict):
        for key in ('$t', '$q', '$s', '$d'):
            if key in serialized:
                return bool(serialized[key])
        return True
    return bool(serialized)


def encode(frames: list) -> list:
    """Delta-encode frames so the page stays small."""
    out, prev = [], {'loc': {}, 'out': {}, 'objs': {}, 'stack': None, 'derived': {}}
    for frame in frames:
        enc = {'k': frame['k'], 'l': frame['l'], 'f': frame['fid'], 'fn': frame['fn']}
        for key, short_key in (('loc', 'lv'), ('out', 'ov'), ('derived', 'dv')):
            cur, old = frame[key], prev[key]
            changed = {n: v for n, v in cur.items()
                       if n not in old or json.dumps(old[n]) != json.dumps(v)}
            removed = [n for n in old if n not in cur]
            if changed:
                enc[short_key] = changed
            if removed:
                enc[short_key + 'x'] = removed
        changed_objs = {str(o): v for o, v in frame['objs'].items()
                        if json.dumps(prev['objs'].get(o)) != json.dumps(v)}
        if changed_objs:
            enc['ob'] = changed_objs
        if frame['stack'] != prev['stack']:
            enc['st'] = frame['stack']
        if frame['outfn']:
            enc['ofn'] = frame['outfn']
        for key in ('cond', 'calc', 'ret', 'callee'):
            if key in frame:
                enc[key] = frame[key]
        out.append(enc)
        merged_objs = dict(prev['objs'])
        merged_objs.update(frame['objs'])
        prev = {'loc': frame['loc'], 'out': frame['out'], 'objs': merged_objs,
                'stack': frame['stack'], 'derived': frame['derived']}
    return out


def dedupe(frames: list) -> list:
    out = []
    for frame in frames:
        if out and frame['k'] == 'line' and out[-1]['k'] == 'line' and out[-1]['l'] == frame['l'] \
                and out[-1]['fid'] == frame['fid'] and 'cond' not in frame \
                and json.dumps(out[-1]['loc']) == json.dumps(frame['loc']):
            continue
        out.append(frame)
    return out


# ── Building ─────────────────────────────────────────────────────────────────

def normalize(value, norm):
    if norm == 'groups':
        return sorted(tuple(sorted(group)) for group in value)
    if norm == 'set':
        return set(value)
    if norm == 'sorted':
        return sorted(value)
    return value


def run_example(problem: dict, spec: dict, setup_ns: dict, call: str, expected: str):
    ns = dict(setup_ns)
    ns.update(VIEW_HELPERS)
    ns['SUDOKU_VALID'] = SUDOKU_VALID
    ns['SUDOKU_BOX_CONFLICT'] = SUDOKU_BOX_CONFLICT
    exec(compile(problem['code'], SOLUTION_FILE, 'exec'), ns)
    ns['NS'] = ns

    call_node = ast.parse(call, mode='eval').body
    func = eval(compile(ast.Expression(call_node.func), '<call>', 'eval'), ns)
    args = [eval(compile(ast.Expression(a), '<arg>', 'eval'), ns) for a in call_node.args]
    graph_info = spec['graph'](args) if 'graph' in spec else None

    analysis = analyze_code(problem['code'])
    object_types = tuple(ns[name] for name in ('ListNode', 'TreeNode', 'RandomNode', 'GraphNode'))
    serializer = Serializer(object_types)
    tracer = Tracer(analysis, spec.get('derived', {}), serializer)

    sys.settrace(tracer.global_trace)
    try:
        result = func(*args)
    finally:
        sys.settrace(None)

    out_spec = spec.get('out')
    shown = result
    if out_spec:
        target = args[0] if out_spec.startswith('arg0') else result
        fn_name = out_spec.split(':', 1)[1] if ':' in out_spec else (
            None if out_spec == 'arg0' else out_spec)
        shown = ns[fn_name](target) if fn_name else target
    if expected is not None:
        want = eval(expected, ns)
        norm = spec.get('norm')
        assert normalize(shown, norm) == normalize(want, norm), (problem['label'], call, shown, want)

    frames = dedupe(build_frames(tracer, analysis))
    truncated = tracer.overflow or len(frames) > MAX_FRAMES
    frames = frames[:MAX_FRAMES]
    return {
        'output': repr(shown), 'expected': expected, 'frames': encode(frames),
        'truncated': truncated, 'graph': graph_info,
    }, analysis


def resolve_iter(viz: list, code: str) -> None:
    """Turn 'iter' loop prefixes into line numbers."""
    lines = code.split('\n')
    for panel in viz:
        for key in ('iter',):
            if key in panel:
                panel[key] = find_line(lines, panel[key])
        edone = panel.get('edone')
        if edone and 'iter' in edone:
            edone['iter'] = find_line(lines, edone['iter'])


def find_line(lines: list, prefix: str) -> int:
    for number, line in enumerate(lines, start=1):
        if line.strip().startswith(prefix):
            return number
    raise ValueError(f'loop not found: {prefix}')


def main() -> None:
    problems, setup = load_problems()
    setup_ns = {}
    exec(compile(setup, '<setup>', 'exec'), setup_ns)  # prints its ready message

    data = []
    total_frames = 0
    for problem in problems:
        spec = SPECS[problem['label']]
        viz = json.loads(json.dumps(spec['viz']))
        resolve_iter(viz, problem['code'])
        examples = []
        analysis = None
        for kind, call, expected in spec['ex']:
            example, analysis = run_example(problem, spec, setup_ns, call, expected)
            example.update(name=kind, input=call.replace(', NS)', ')').replace('run_ops(', 'ops('))
            examples.append(example)
            total_frames += len(example['frames'])
            flag = ' (TRUNCATED)' if example['truncated'] else ''
            print(f"{problem['label']:>5} {kind:<28} {len(example['frames']):>5} frames{flag}")
        data.append({
            'label': problem['label'], 'title': problem['title'], 'topic': problem['topic'],
            'tier': problem['tier'], 'link': problem['link'], 'task': problem['task'],
            'code': problem['code'], 'complexity': problem['complexity'], 'notes': problem['notes'],
            'spans': analysis['spans'], 'comments': analysis['comments'],
            'loops': {str(k): v['kind'] for k, v in analysis['headers'].items()},
            'viz': viz, 'examples': examples,
        })

    payload = json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
    html = TEMPLATE_PATH.read_text().replace('/*__DATA__*/null', payload)
    OUTPUT_PATH.write_text(html)
    size_mb = OUTPUT_PATH.stat().st_size / 1e6
    print(f'Wrote {OUTPUT_PATH} — {len(data)} problems, {total_frames} frames, {size_mb:.1f} MB')


if __name__ == '__main__':
    main()

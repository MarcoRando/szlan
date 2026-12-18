import argparse as ap
import sys
from dataclasses import dataclass
from typing import Callable

sys.path.append("../../../")

from szlan.directions.directions import GENERATORS, QRDirectionGenerator
from szlan.optimizer.cbo import CBO
from szlan.optimizer.pso import PSO
from szlan.optimizer.rs import RandomSearch
from szlan.optimizer.szlan import SZLan
from szlan.optimizer.one_plus_lam import OnePlusLamES
from szlan.optimizer.de import DifferentialEvolution


STRUCTURED = 'structured'
SPHERICAL = 'spherical'


# @dataclass
# class AlgoSpec:
#     add_args: Callable[[ap.ArgumentParser], None]
#     params: list
#     build: Callable



# def _add_es_args(parser):
#     parser.add_argument("--sigma", default=0.1, type=float, help='initial mutation step size')
#     parser.add_argument("--inc", default=1.5, type=float, help='step-size increase factor on success (decrease is inc^(-1/4))')
#     parser.add_argument("--batch-size", default=1, type=int, help='offspring per iteration (1 = classic (1+1)-ES)')


# def _build_es(args, ctx):
#     optimizer_seed = 873 * ctx['base_seed'] + 564 + ctx['rep']
#     return OnePlusLamES(x0=ctx['x0'], sigma=args.sigma, inc=args.inc,
#                         batch_size=args.batch_size,
#                         seed=optimizer_seed, device=ctx['device'], dtype=ctx['dtype'])



# def _add_de_args(parser):
#     parser.add_argument("--n-particles", default=50, type=int, help='Population size')
#     parser.add_argument("--init-std", default=1.0, type=float, help='Std of the initial population around x0')
#     parser.add_argument("--F", default=0.8, type=float, help='Differential weight')
#     parser.add_argument("--CR", default=0.9, type=float, help='Crossover probability')
#     parser.add_argument("--strategy", default='rand1', choices=['rand1', 'best1'], help='Mutation strategy')
#     parser.add_argument("--batch-size", default=None, type=int,
#                         help='Candidates evaluated per ask (default: whole population)')


# def _build_de(args, ctx):
#     optimizer_seed = 873 * ctx['base_seed'] + 564 + ctx['rep']
#     return DifferentialEvolution(x0=ctx['x0'], n_particles=args.n_particles, init_std=args.init_std,
#                                  F=args.F, CR=args.CR, strategy=args.strategy,
#                                  batch_size=args.batch_size,
#                                  seed=optimizer_seed, device=ctx['device'], dtype=ctx['dtype'])




# def _add_szlan_args(parser, with_beta):
#     parser.add_argument("--gamma", default=0.1, type=float, help='stepsize')
#     if with_beta:
#         parser.add_argument("--beta", default=10.0, type=float, help='exploration parameter for langevin')
#     parser.add_argument("--l", default=1, type=int, help='Number of directions')
#     parser.add_argument("--s", default=1, type=int, help='Number of direction matrices')
#     parser.add_argument("--h", default=1e-5, type=float, help='Discretization parameter')


def build_szlan(params):
    base_seed, rep = params['base_seed'], params['rep']
    direction_seed = 132 * base_seed + 981 + rep
    optimizer_seed = 873 * base_seed + 564 + rep

#    direction_generator = GENERATORS['qr'](d=params['d'], l=params['l'], s=params['s'], seed=direction_seed, device=params['device'], dtype=params['dtype'])


    direction_generator = QRDirectionGenerator(d=params['d'], l=params['l'], s=params['s'],\
                                               seed=direction_seed, device=params['device'], dtype=params['dtype'])
    
    algo_params = {
        'x0': params['x0'], 'gamma': params['gamma'], 'h': params['h'],
        'direction_generator': direction_generator, 'seed': optimizer_seed,
        'device': params['device'], 'dtype': params['dtype'], 'beta' : params['beta']
    }
    return SZLan(**algo_params)




# ALGORITHMS = {

#     'szd': AlgoSpec(lambda p: _add_szlan_args(p, False), ['gamma', 'l', 's', 'h'], lambda a, c: _build_szlan(a, c, only_fd=True, direction_type=STRUCTURED)),
#     'zd': AlgoSpec(lambda p: _add_szlan_args(p, False), ['gamma', 'l', 's', 'h'], lambda a, c: _build_szlan(a, c, only_fd=True, direction_type=SPHERICAL)),
#     'szlan': AlgoSpec(lambda p: _add_szlan_args(p, True), ['gamma', 'beta', 'l', 's', 'h'], lambda a, c: _build_szlan(a, c, only_fd=False, direction_type=STRUCTURED)),
#     'zlan': AlgoSpec(lambda p: _add_szlan_args(p, True), ['gamma', 'beta', 'l', 's', 'h'], lambda a, c: _build_szlan(a, c, only_fd=False, direction_type=SPHERICAL)),
#     'rs': AlgoSpec(_add_rs_args, ['sigma', 'batch_size'], _build_rs),
#     'cbo': AlgoSpec(_add_cbo_args, ['n_particles', 'init_std', 'lam', 'sigma', 'alpha', 'dt', 'anisotropic', 'batch_size'], _build_cbo),
#     'pso': AlgoSpec(_add_pso_args, ['n_particles', 'init_std', 'v_init_std', 'w', 'c1', 'c2', 'v_max', 'batch_size'], _build_pso),
#     'one_plus_lam': AlgoSpec(_add_es_args, ['sigma', 'inc', 'batch_size'], _build_es),
#     'de': AlgoSpec(_add_de_args, ['n_particles', 'init_std', 'F', 'CR', 'strategy', 'batch_size'], _build_de),
# }


# def get_algorithm_params(args):
#     return {name: getattr(args, name) for name in ALGORITHMS[args.algorithm].params}


#def build_algorithm(args, ctx):
#    return ALGORITHMS[args.algorithm].build(args, ctx)
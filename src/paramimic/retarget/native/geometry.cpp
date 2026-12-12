// Exact MuJoCo kinematics with a reverse tree force pullback for hinge joints.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#include <mujoco/mujoco.h>

extern "C" void trajectory_points(
    uintptr_t model_address, uintptr_t data_address, const double* states,
    int frames, int root_address, const int* joint_ids, const int* body_ids,
    int body_count, const int* sole_bodies, const double* sole_local,
    int sole_count, double* positions, double* axes, double* anchors) {
    const mjModel* model = reinterpret_cast<const mjModel*>(model_address);
    mjData* data = reinterpret_cast<mjData*>(data_address);
    const int point_count = body_count + sole_count;
    for (int frame = 0; frame < frames; ++frame) {
        const double* state = states + frame * 36;
        std::memcpy(data->qpos, model->qpos0, model->nq * sizeof(double));
        std::memcpy(data->qpos + root_address, state, 7 * sizeof(double));
        for (int joint = 0; joint < 29; ++joint) {
            data->qpos[model->jnt_qposadr[joint_ids[joint]]] = state[7 + joint];
        }
        mj_kinematics(model, data);
        for (int point_index = 0; point_index < point_count; ++point_index) {
            double* point = positions + (frame * point_count + point_index) * 3;
            if (point_index < body_count) {
                std::memcpy(point, data->xpos + body_ids[point_index] * 3, 3 * sizeof(double));
            } else {
                const int sole_index = point_index - body_count;
                const int body = sole_bodies[sole_index];
                const double* local = sole_local + sole_index * 3;
                const double* rotation = data->xmat + body * 9;
                for (int dimension = 0; dimension < 3; ++dimension) {
                    point[dimension] = data->xpos[body * 3 + dimension]
                        + rotation[dimension * 3] * local[0]
                        + rotation[dimension * 3 + 1] * local[1]
                        + rotation[dimension * 3 + 2] * local[2];
                }
            }
        }
        for (int joint = 0; joint < 29; ++joint) {
            const int destination = (frame * 29 + joint) * 3;
            std::memcpy(axes + destination, data->xaxis + joint_ids[joint] * 3, 3 * sizeof(double));
            std::memcpy(anchors + destination, data->xanchor + joint_ids[joint] * 3, 3 * sizeof(double));
        }
    }
}

extern "C" void trajectory_pullback(
    uintptr_t model_address, int frames, const int* joint_ids,
    const int* point_bodies, int point_count, const double* positions,
    const double* axes, const double* anchors, const double* point_gradient,
    double* joint_gradient) {
    const mjModel* model = reinterpret_cast<const mjModel*>(model_address);
    std::vector<double> forces(model->nbody * 3);
    std::vector<double> moments(model->nbody * 3);
    for (int frame = 0; frame < frames; ++frame) {
        std::fill(forces.begin(), forces.end(), 0.0);
        std::fill(moments.begin(), moments.end(), 0.0);
        for (int point_index = 0; point_index < point_count; ++point_index) {
            const int offset = (frame * point_count + point_index) * 3;
            const double* point = positions + offset;
            const double* derivative = point_gradient + offset;
            double* force = forces.data() + point_bodies[point_index] * 3;
            double* moment = moments.data() + point_bodies[point_index] * 3;
            for (int dimension = 0; dimension < 3; ++dimension) {
                force[dimension] += derivative[dimension];
                const int next = (dimension + 1) % 3;
                const int last = (dimension + 2) % 3;
                moment[dimension] += point[next] * derivative[last] - point[last] * derivative[next];
            }
        }
        for (int body = model->nbody - 1; body > 0; --body) {
            const int parent = model->body_parentid[body];
            for (int dimension = 0; dimension < 3; ++dimension) {
                forces[parent * 3 + dimension] += forces[body * 3 + dimension];
                moments[parent * 3 + dimension] += moments[body * 3 + dimension];
            }
        }
        for (int joint = 0; joint < 29; ++joint) {
            const int body = model->jnt_bodyid[joint_ids[joint]];
            const double* force = forces.data() + body * 3;
            const double* moment = moments.data() + body * 3;
            const double* axis = axes + (frame * 29 + joint) * 3;
            const double* anchor = anchors + (frame * 29 + joint) * 3;
            double derivative = 0.0;
            for (int dimension = 0; dimension < 3; ++dimension) {
                const int next = (dimension + 1) % 3;
                const int last = (dimension + 2) % 3;
                derivative += axis[dimension] * (moment[dimension]
                    - (anchor[next] * force[last] - anchor[last] * force[next]));
            }
            joint_gradient[frame * 29 + joint] = derivative;
        }
    }
}

#include <Eigen/Sparse>
#include <Eigen/Dense>

extern "C" int gauss_newton_step(
    uintptr_t model_address, int frames, const int* joint_ids,
    const int* point_bodies, int point_count, const double* positions,
    const double* axes, const double* anchors, const double* contact,
    const double* radii, const double* command_jacobians, int command_count,
    const double* gradient, const unsigned char* active,
    double pose_curvature, double contact_curvature, double ground_curvature,
    double acceleration_curvature, double jerk_curvature, double damping,
    double ground_margin, double* direction) {
    const mjModel* model = reinterpret_cast<const mjModel*>(model_address);
    const int variable_count = frames * 29;
    std::vector<Eigen::Triplet<double>> entries;
    entries.reserve(variable_count * 15);
    auto append = [&](int row, int column, double value) {
        if (!active[row] && !active[column]) {
            entries.emplace_back(row, column, value);
        }
    };
    for (int variable = 0; variable < variable_count; ++variable) {
        entries.emplace_back(variable, variable, active[variable] ? 1.0 : pose_curvature + damping);
    }
    const double coefficients[2][4] = {{1.0, -2.0, 1.0, 0.0}, {-1.0, 3.0, -3.0, 1.0}};
    const double curvatures[2] = {acceleration_curvature, jerk_curvature};
    for (int order = 2; order <= 3; ++order) {
        for (int frame = 0; frame < frames - order; ++frame) {
            for (int joint = 0; joint < 29; ++joint) {
                for (int row = 0; row <= order; ++row) {
                    for (int column = 0; column <= order; ++column) {
                        append((frame + row) * 29 + joint, (frame + column) * 29 + joint,
                            curvatures[order - 2] * coefficients[order - 2][row] * coefficients[order - 2][column]);
                    }
                }
            }
        }
    }
    const int sole_count = point_count - 24;
    for (int frame = 0; frame < frames; ++frame) {
        for (int sole = 0; sole < sole_count; ++sole) {
            const int point_index = 24 + sole;
            const double* point = positions + (frame * point_count + point_index) * 3;
            const bool touching = contact[frame * sole_count + sole] != 0.0;
            const bool penetrating = point[2] - radii[sole] < ground_margin;
            if (!touching && !penetrating) {
                continue;
            }
            std::vector<int> ancestors;
            std::vector<Eigen::Vector3d> derivatives;
            for (int joint = 0; joint < 29; ++joint) {
                int body = point_bodies[point_index];
                const int joint_body = model->jnt_bodyid[joint_ids[joint]];
                while (body != 0 && body != joint_body) {
                    body = model->body_parentid[body];
                }
                if (body == 0 || active[frame * 29 + joint]) {
                    continue;
                }
                const double* axis = axes + (frame * 29 + joint) * 3;
                const double* anchor = anchors + (frame * 29 + joint) * 3;
                const Eigen::Vector3d relative(point[0] - anchor[0], point[1] - anchor[1], point[2] - anchor[2]);
                derivatives.push_back(Eigen::Vector3d(axis[0], axis[1], axis[2]).cross(relative));
                ancestors.push_back(joint);
            }
            for (size_t row = 0; row < ancestors.size(); ++row) {
                for (size_t column = 0; column < ancestors.size(); ++column) {
                    double curvature = touching ? contact_curvature * derivatives[row].dot(derivatives[column]) : 0.0;
                    curvature += penetrating ? ground_curvature * derivatives[row][2] * derivatives[column][2] : 0.0;
                    append(frame * 29 + ancestors[row], frame * 29 + ancestors[column], curvature);
                }
            }
        }
    }
    Eigen::SparseMatrix<double> hessian(variable_count, variable_count);
    hessian.setFromTriplets(entries.begin(), entries.end());
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> factorization;
    factorization.compute(hessian);
    if (factorization.info() != Eigen::Success) {
        return 1;
    }
    Eigen::MatrixXd right_hand_side(variable_count, command_count + 1);
    for (int variable = 0; variable < variable_count; ++variable) {
        right_hand_side(variable, 0) = active[variable] ? 0.0 : -gradient[variable];
        for (int command = 0; command < command_count; ++command) {
            right_hand_side(variable, command + 1) = active[variable] ? 0.0 : command_jacobians[command * variable_count + variable];
        }
    }
    const Eigen::MatrixXd solved = factorization.solve(right_hand_side);
    Eigen::VectorXd step = solved.col(0);
    if (command_count > 0) {
        const Eigen::MatrixXd commands = right_hand_side.rightCols(command_count);
        const Eigen::MatrixXd inverse_commands = solved.rightCols(command_count);
        const Eigen::MatrixXd small_system = Eigen::MatrixXd::Identity(command_count, command_count) + commands.transpose() * inverse_commands;
        step -= inverse_commands * small_system.ldlt().solve(commands.transpose() * step);
    }
    std::memcpy(direction, step.data(), variable_count * sizeof(double));
    return 0;
}

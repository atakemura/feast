FROM ubuntu:22.04

ENV DEBIAN_FRONTEND noninteractive

RUN apt-get update && apt install -y wget bzip2 coreutils

RUN wget --quiet https://repo.anaconda.com/miniconda/Miniconda3-py310_23.1.0-1-Linux-x86_64.sh -O ~/miniconda.sh && \
    bash ~/miniconda.sh -b -p /opt/conda && \
    rm ~/miniconda.sh

ENV PATH /opt/conda/bin:$PATH
ENV LANG=C.UTF-8 LC_ALL=C.UTF-8

RUN apt --allow-releaseinfo-change update && \
    apt install -y openssh-server tzdata graphviz build-essential && \
    apt install -y ffmpeg libsm6 libxext6 qt6-base-dev libxcb-cursor0 libxcb-xinerama0 nodejs

RUN conda install -c conda-forge --yes --quiet --no-update-deps clingo

RUN pip install \
    expecttest \
    pytest \
    pandas \
    scikit-learn \
    natsort \
    optuna \
    anchor-exp \
    pydotplus \
    liac-arff \
    category_encoders \
    timeout-decorator

RUN pip install pyxai

RUN pip install \
    ipywidgets \
    jupyterlab \
    matplotlib \
    plotly \
    nodejs \
    seaborn

RUN mkdir /workspace

COPY jupyter_notebook_config.py /root/.jupyter/

RUN ( \
    echo 'LogLevel DEBUG2'; \
    echo 'PermitRootLogin yes'; \
    echo 'PasswordAuthentication yes'; \
    echo 'Subsystem sftp /usr/lib/openssh/sftp-server'; \
  ) > /etc/ssh/sshd_config_pytorch_lab \
  && mkdir /run/sshd

RUN echo 'root:password' | chpasswd

CMD ["/usr/sbin/sshd", "-D", "-e", "-f", "/etc/ssh/sshd_config_pytorch_lab"]
